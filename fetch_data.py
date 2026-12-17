"""Extract selected members from the Mendeley zip via HTTP Range requests, without downloading the whole 1.6 GB archive."""
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

URL = ("https://data.mendeley.com/public-files/datasets/wvnwz4pzx9/files/"
       "42d86540-91d6-4cc9-b590-705e3a47343d/file_downloaded")
OUT = Path(__file__).parent / "data"
# Mendeley rejects urllib's default User-Agent with 403.
UA = {"User-Agent": "Mozilla/5.0"}


class HttpRangeFile(io.RawIOBase):
    def __init__(self, url):
        req = urllib.request.Request(url, headers={**UA, "Range": "bytes=0-0"})
        with urllib.request.urlopen(req, timeout=60) as r:
            if r.status != 206:
                raise RuntimeError(f"Range request not honoured (HTTP {r.status})")
            self.url = r.geturl()
            self.size = int(r.headers["Content-Range"].rsplit("/", 1)[1])
        self.pos = 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = {0: offset, 1: self.pos + offset, 2: self.size + offset}[whence]
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        if n == 0 or self.pos >= self.size:
            return b""
        end = min(self.pos + n, self.size) - 1
        req = urllib.request.Request(self.url, headers={**UA, "Range": f"bytes={self.pos}-{end}"})
        with urllib.request.urlopen(req, timeout=300) as r:
            if r.status != 206:
                raise RuntimeError(f"Range request not honoured (HTTP {r.status})")
            data = r.read()
        self.pos += len(data)
        return data

    def readinto(self, b):
        data = self.read(len(b))
        b[:len(data)] = data
        return len(data)


def main():
    f = HttpRangeFile(URL)
    zf = zipfile.ZipFile(io.BufferedReader(f, buffer_size=1 << 20))
    infos = zf.infolist()
    if len(sys.argv) == 1:
        for i in infos:
            if not i.filename.lower().endswith((".jpg", ".jpeg", ".png")):
                print(f"{i.file_size:>12}  {i.filename}")
        print(f"total members: {len(infos)}")
        return
    OUT.mkdir(exist_ok=True)
    for i in infos:
        if any(k.lower() in i.filename.lower() for k in sys.argv[1:]) and not i.is_dir():
            target = OUT / Path(i.filename).name
            target.write_bytes(zf.read(i))
            print(f"saved {target} ({i.file_size} bytes)")


if __name__ == "__main__":
    main()
