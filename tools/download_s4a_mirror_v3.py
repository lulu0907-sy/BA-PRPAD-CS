#!/usr/bin/env python
# -*- coding: utf-8 -*-
from __future__ import print_function
import errno
import fcntl
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
from multiprocessing.dummy import Pool
try:
    from urllib.parse import quote, urljoin
except ImportError:
    from urllib import quote
    from urlparse import urljoin

BASE = '/data/sy/BA-PRAD'
ROOT = BASE + '/datasets/Sen4AgriNet'
HOST = 'https://hf-mirror.com'
REPO = 'orion-ai-lab/S4A'
REVISION = '4eb44157012b9ec251767721d6bae55cf0c564e2'
GROUPS = ['data/%s/%s' % (y, t) for y in ('2019', '2020')
          for t in ('31TCF', '31TCG', '31TDG')]
MANIFEST = ROOT + '/mirror_manifest_v2.json'
WORKERS = int(os.environ.get('S4A_WORKERS', '8'))
MAX_RETRIES = 10
STOP = threading.Event()
LOG_LOCK = threading.Lock()
CURL = ['curl', '-q', '-4', '-f', '-L', '-sS', '--connect-timeout', '30',
        '--proto', '=https', '--proto-redir', '=https']


def log(s):
    with LOG_LOCK:
        print(s)
        sys.stdout.flush()


def mkdir(path):
    try:
        os.makedirs(path)
    except OSError as e:
        if e.errno != errno.EEXIST or not os.path.isdir(path):
            raise


def size(path):
    try:
        return os.stat(path).st_size
    except OSError as e:
        if e.errno == errno.ENOENT:
            return 0
        raise


def gib(n):
    return n / float(1024 ** 3)


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def valid(path, item):
    return (os.path.isfile(path) and size(path) == item['size']
            and digest(path) == item['sha256'])


def get_json(url):
    fd, header = tempfile.mkstemp(dir=BASE + '/tmp')
    os.close(fd)
    try:
        raw = subprocess.check_output(CURL + ['--retry', '3', '--max-time',
            '180', '-D', header, url], close_fds=True)
        with open(header, 'rb') as f:
            text = f.read().decode('iso-8859-1')
        blocks = [b for b in re.split(r'\r?\n\r?\n', text)
                  if b.startswith('HTTP/')]
        nxt = None
        for line in (blocks[-1] if blocks else '').splitlines():
            if line.lower().startswith('link:'):
                match = re.search(r'<([^>]+)>\s*;\s*rel="?next"?', line)
                if match:
                    nxt = urljoin(url, match.group(1))
                    if nxt.startswith('https://huggingface.co/'):
                        nxt = HOST + nxt[len('https://huggingface.co'):]
                    if not nxt.startswith(HOST + '/'):
                        raise RuntimeError('UNEXPECTED PAGINATION HOST')
        return json.loads(raw.decode('utf-8')), nxt
    finally:
        os.unlink(header)


def validate_manifest(manifest):
    if manifest['repo'] != REPO or manifest['revision'] != REVISION:
        raise RuntimeError('MANIFEST REPO OR REVISION MISMATCH')
    files = manifest['files']
    paths = set()
    for f in files:
        p = f['path']
        if (p in paths or '..' in p.split('/') or not p.endswith('.nc')
                or not any(p.startswith(g + '/') for g in GROUPS)
                or f['size'] <= 0 or not re.match(r'^[0-9a-f]{64}$', f['sha256'])):
            raise RuntimeError('INVALID MANIFEST: ' + p)
        paths.add(p)
    for group in GROUPS:
        subset = [f for f in files if f['path'].startswith(group + '/')]
        if not subset:
            raise RuntimeError('EMPTY GROUP: ' + group)
        log('%s FILES=%d SIZE_GiB=%.2f' % (group, len(subset),
            gib(sum(f['size'] for f in subset))))
    return sorted(files, key=lambda f: f['path'])


def get_manifest():
    if os.path.isfile(MANIFEST):
        with open(MANIFEST, 'r') as f:
            manifest = json.load(f)
        log('REUSE_EXISTING_MANIFEST')
        return validate_manifest(manifest)
    files = []
    for group in GROUPS:
        url = HOST + '/api/datasets/' + REPO + '/tree/' + REVISION + '/' + group + '?recursive=true'
        pages = set()
        count = 0
        while url:
            if url in pages:
                raise RuntimeError('PAGINATION LOOP')
            pages.add(url)
            entries, url = get_json(url)
            if not isinstance(entries, list):
                raise RuntimeError('INVALID API RESPONSE')
            for item in entries:
                p = item.get('path', '')
                if item.get('type') == 'file' and p.startswith(group + '/') and p.endswith('.nc'):
                    files.append({'path': p, 'size': int(item['size']),
                                  'sha256': item.get('lfs', {}).get('oid', '')})
                    count += 1
        log('INVENTORY %s FILES=%d PAGES=%d' % (group, count, len(pages)))
    manifest = {'repo': REPO, 'revision': REVISION, 'files': files}
    files = validate_manifest(manifest)
    tmp = MANIFEST + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(manifest, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.rename(tmp, MANIFEST)
    return files


def download_one(item):
    if STOP.is_set():
        return False
    relative = item['path']
    target = os.path.join(ROOT, relative)
    part = target + '.part'
    expected = item['size']
    try:
        mkdir(os.path.dirname(target))
        if os.path.lexists(target):
            ok = valid(target, item)
            log(('SKIP_VALID ' if ok else 'EXISTING_FILE_INVALID ') + relative)
            return ok
        url = HOST + '/datasets/' + REPO + '/resolve/' + REVISION + '/' + quote(relative.encode('utf-8'), safe='/')
        for attempt in range(1, MAX_RETRIES + 1):
            if STOP.is_set():
                return False
            offset = size(part)
            if offset > expected:
                log('PARTIAL_OVERSIZE ' + relative)
                return False
            if offset < expected:
                log('DOWNLOAD %s ATTEMPT=%d/%d OFFSET=%d/%d' %
                    (relative, attempt, MAX_RETRIES, offset, expected))
                rc = subprocess.call(CURL + ['--speed-limit', '1024', '--speed-time', '120',
                    '-C', '-', '-o', part, url], close_fds=True)
                if rc in (23, 26):
                    STOP.set()
                    log('LOCAL_IO_ERROR CURL_RC=%d %s' % (rc, relative))
                    return False
                if rc in (33, 36):
                    log('RESUME_REJECTED CURL_RC=%d %s PART_PRESERVED' % (rc, relative))
                    return False
                if rc:
                    log('CURL_ERROR=%d %s' % (rc, relative))
            if os.path.isfile(part) and size(part) == expected:
                with open(part, 'r+b') as f:
                    os.fsync(f.fileno())
                if valid(part, item):
                    if os.path.lexists(target):
                        log('TARGET_ALREADY_EXISTS ' + relative)
                        return False
                    os.rename(part, target)
                    log('COMPLETE SHA256_PASS ' + relative)
                    return True
                # Keep a corrupt copy for diagnosis; retry on next invocation.
                bad = part + '.bad.' + str(int(time.time())) + '.' + str(os.getpid())
                os.rename(part, bad)
                log('SHA256_MISMATCH PRESERVED=' + bad)
                return False
            log('RETRY %s SAVED_BYTES=%d' % (relative, size(part)))
            if attempt < MAX_RETRIES:
                STOP.wait(min(60, 5 * attempt))
        log('FAILED ' + relative)
        return False
    except (IOError, OSError) as e:
        STOP.set()
        log('LOCAL_ERROR %s %s' % (relative, e))
        return False


def main():
    if not 1 <= WORKERS <= 32:
        raise RuntimeError('S4A_WORKERS MUST BE 1..32')
    mkdir(ROOT)
    mkdir(BASE + '/tmp')
    lock = open(ROOT + '/.s4a_mirror.lock', 'a')
    try:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except IOError:
        raise RuntimeError('ANOTHER DOWNLOAD IS RUNNING')
    fd, probe = tempfile.mkstemp(dir=ROOT)
    with os.fdopen(fd, 'wb') as f:
        f.write(b'S4A_DISK_TEST')
        f.flush()
        os.fsync(f.fileno())
    os.unlink(probe)
    log('DISK_WRITE_TEST = PASS')
    log('HOST = ' + HOST)
    log('REVISION = ' + REVISION)
    files = get_manifest()
    pending = []
    checked = set()
    remaining = 0
    for item in files:
        target = os.path.join(ROOT, item['path'])
        if os.path.lexists(target):
            if not valid(target, item):
                raise RuntimeError('EXISTING_FILE_INVALID: ' + target)
            checked.add(item['path'])
            if len(checked) % 100 == 0:
                log('EXISTING_SHA256_PASS=%d' % len(checked))
        else:
            partial = size(target + '.part')
            if partial > item['size']:
                raise RuntimeError('PARTIAL_OVERSIZE: ' + target)
            remaining += item['size'] - partial
            pending.append(item)
    disk = os.statvfs(ROOT)
    free = disk.f_bavail * disk.f_frsize
    log('TOTAL_FILES = %d' % len(files))
    log('ALREADY_VALID = %d' % len(checked))
    log('PENDING_FILES = %d' % len(pending))
    log('TOTAL_SIZE_GiB = %.2f' % gib(sum(f['size'] for f in files)))
    log('REMAINING_GiB = %.2f' % gib(remaining))
    log('FREE_DISK_GiB = %.2f' % gib(free))
    if free < remaining + 2 * 1024 ** 3:
        raise RuntimeError('INSUFFICIENT_DISK_SPACE')
    log('DISK_SPACE_CHECK = PASS')
    if pending:
        log('FIRST_FILE_TEST_START')
        first = pending.pop(0)
        if not download_one(first):
            raise RuntimeError('FIRST_FILE_TEST_FAILED')
        checked.add(first['path'])
        log('FIRST_FILE_TEST = PASS')
    log('PARALLEL_DOWNLOAD WORKERS=%d' % WORKERS)
    def run(item):
        return item['path'], download_one(item)
    failed = 0
    if pending:
        pool = Pool(WORKERS)
        try:
            for path, success in pool.imap_unordered(run, pending):
                if success:
                    checked.add(path)
                else:
                    failed += 1
                log('PROGRESS %d/%d FAILED=%d' % (len(checked), len(files), failed))
        finally:
            pool.close()
            pool.join()
    total = 0
    for group in GROUPS:
        subset = [f for f in files if f['path'].startswith(group + '/')]
        n = sum(1 for f in subset if f['path'] in checked and
                os.path.isfile(os.path.join(ROOT, f['path'])) and
                size(os.path.join(ROOT, f['path'])) == f['size'])
        total += n
        log('%s SHA256_VALID=%d/%d STATUS=%s' % (group, n, len(subset),
            'PASS' if n == len(subset) else 'FAIL'))
    log('TOTAL_EXPECTED = %d' % len(files))
    log('TOTAL_VALID = %d' % total)
    if total == len(files) and not STOP.is_set():
        log('FINAL_STATUS = PASS')
        return 0
    log('FINAL_STATUS = INCOMPLETE')
    return 1


if __name__ == '__main__':
    try:
        sys.exit(main())
    except Exception as e:
        log('FATAL: %s' % e)
        log('FINAL_STATUS = FAIL')
        sys.exit(1)
