#!/usr/bin/env python3
"""Local GPU memory reservation service; sizes are in MiB."""
import argparse
import ctypes
import json
import os
import signal
import socket
import sys
import time
from pathlib import Path

MIB = 1024 * 1024
FREE_HEADROOM_MIB = 1024
SOCKET = Path(os.environ.get('XDG_RUNTIME_DIR', f'/tmp/gpu-memory-service-{os.getuid()}')) / 'gpu-memory-service.sock'

class CUDA:
    def __init__(self, device):
        self.lib = ctypes.CDLL('libcudart.so.12')
        self.lib.cudaSetDevice.argtypes = [ctypes.c_int]
        self.lib.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
        self.lib.cudaFree.argtypes = [ctypes.c_void_p]
        self.lib.cudaMemGetInfo.argtypes = [ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)]
        self.lib.cudaGetErrorString.argtypes = [ctypes.c_int]
        self.lib.cudaGetErrorString.restype = ctypes.c_char_p
        self.check(self.lib.cudaSetDevice(device))
        self.blocks = []
    def check(self, result):
        if result:
            raise RuntimeError(self.lib.cudaGetErrorString(result).decode())
    def resize(self, target, chunk):
        current = sum(size for _, size in self.blocks)
        while current > target:
            ptr, size = self.blocks[-1]
            self.check(self.lib.cudaFree(ptr))
            self.blocks.pop()
            current -= size
        while current < target:
            size = min(chunk, target - current)
            ptr = ctypes.c_void_p()
            self.check(self.lib.cudaMalloc(ctypes.byref(ptr), size * MIB))
            self.blocks.append((ptr, size))
            current += size
    def status(self):
        free, total = ctypes.c_size_t(), ctypes.c_size_t()
        self.check(self.lib.cudaMemGetInfo(ctypes.byref(free), ctypes.byref(total)))
        return {'reserved_mib': sum(size for _, size in self.blocks), 'free_mib': free.value // MIB, 'total_mib': total.value // MIB}

def request(command):
    with socket.socket(socket.AF_UNIX) as client:
        client.settimeout(30)
        client.connect(str(SOCKET))
        client.sendall((json.dumps(command) + '\n').encode())
        with client.makefile() as stream:
            return json.loads(stream.readline())

def serve(device, chunk, initial, auto_start=True):
    SOCKET.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if SOCKET.exists():
        try:
            request({'action': 'status'})
        except (ConnectionRefusedError, FileNotFoundError):
            SOCKET.unlink(missing_ok=True)
        else:
            raise RuntimeError('service is already running')
    cuda = CUDA(device)
    auto_fill = initial == 'fill' and auto_start
    def fill():
        # Reserve free memory for other GPU processes; reported free is a snapshot.
        free = cuda.status()['free_mib']
        for size in (chunk, 16, 1):
            while free - FREE_HEADROOM_MIB >= size:
                try:
                    cuda.resize(sum(n for _, n in cuda.blocks) + size, chunk)
                except RuntimeError:
                    break
                free = cuda.status()['free_mib']
    if initial == 'fill':
        fill()
    next_fill = time.monotonic() + 5
    running = True
    def stop(*_):
        nonlocal running
        running = False
    import threading
    if threading.current_thread() is threading.main_thread():
        signal.signal(signal.SIGTERM, stop)
        signal.signal(signal.SIGINT, stop)
    with socket.socket(socket.AF_UNIX) as server:
        server.bind(str(SOCKET))
        os.chmod(SOCKET, 0o600)
        server.listen(5)
        server.settimeout(1)
        try:
            while running:
                if auto_fill and time.monotonic() >= next_fill:
                    try:
                        fill()
                    except RuntimeError as exc:
                        print(f'fill failed: {exc}', file=sys.stderr, flush=True)
                    next_fill = time.monotonic() + 5
                try:
                    conn, _ = server.accept()
                except socket.timeout:
                    continue
                with conn:
                    conn.settimeout(5)
                    try:
                        with conn.makefile('r') as stream:
                            message = json.loads(stream.readline(4096))
                        action = message.get('action')
                        if action == 'set':
                            target = message['mib']
                            if type(target) is not int or target < 0:
                                raise ValueError('size must be a nonnegative integer')
                            auto_fill = False
                            cuda.resize(target, chunk)
                        elif action == 'auto':
                            enabled = message.get('enabled')
                            if type(enabled) is not bool:
                                raise ValueError('enabled must be a boolean')
                            auto_fill = enabled
                            if enabled:
                                next_fill = time.monotonic() + 5
                        elif action == 'fill':
                            auto_fill = True
                            fill()
                            next_fill = time.monotonic() + 5
                        elif action == 'stop':
                            running = False
                        elif action != 'status':
                            raise ValueError('unknown action')
                        result = {'ok': True, 'auto_fill': auto_fill, **cuda.status()}
                    except Exception as exc:
                        result = {'ok': False, 'error': str(exc)}
                        try:
                            result.update(cuda.status())
                        except Exception:
                            pass
                    conn.sendall((json.dumps(result) + '\n').encode())
        finally:
            SOCKET.unlink(missing_ok=True)
            cuda.resize(0, chunk)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    service = sub.add_parser('serve')
    service.add_argument('--device', type=int, default=0)
    service.add_argument('--chunk-mib', type=int, default=256)
    service.add_argument('--initial', choices=('fill', 'empty'), default='fill')
    service.add_argument('--auto', choices=('on', 'off'), default='on')
    setting = sub.add_parser('set')
    setting.add_argument('mib', type=int)
    auto = sub.add_parser('auto')
    auto.add_argument('mode', choices=('on', 'off'))
    sub.add_parser('status')
    sub.add_parser('fill')
    sub.add_parser('stop')
    args = parser.parse_args()
    try:
        if args.action == 'serve':
            if args.chunk_mib <= 0:
                parser.error('--chunk-mib must be positive')
            serve(args.device, args.chunk_mib, args.initial, args.auto == 'on')
        else:
            command = {'action': args.action}
            if args.action == 'set':
                command['mib'] = args.mib
            elif args.action == 'auto':
                command['enabled'] = args.mode == 'on'
            result = request(command)
            print(json.dumps(result, ensure_ascii=False))
            if not result['ok']:
                sys.exit(1)
    except (OSError, RuntimeError) as exc:
        print(f'error: {exc}', file=sys.stderr)
        sys.exit(1)

if __name__ == '__main__':
    main()
