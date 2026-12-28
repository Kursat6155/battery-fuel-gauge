"""Fetch the needed Tesla 2170 data members with HTTP range requests.

Standard library only. The archive is read through a seekable range reader
with a 1 MB read-ahead block cache; zipfile verifies each member's CRC.
"""

from __future__ import annotations

import argparse
import io
import re
import shutil
import sys
import urllib.request
import zipfile
from collections import OrderedDict
from pathlib import Path, PurePosixPath
from typing import Any, Callable

ARCHIVE_URL = "https://borealisdata.ca/api/access/datafile/1187117"
BLOCK_SIZE = 1 << 20
TARGET_TEMPERATURES = ("25C", "0C", "-10C")
# The archive holds four cells; the study uses this one.
CELL = "m80"
NEEDED_CYCLES = (
    "8_C_20_Discharge_Charge",
    "10_REORDERED1",
    "12_REORDERED2",
    "14_REORDERED3",
    "16_REORDERED4",
    "18_REORDERED5",
    "20_REORDERED6",
    "22_REORDERED7",
    "24_REORDERED8",
    "26_HWCUST1",
    "30_HWGRADE1",
)
README_NAME = "Readme-Description of Data.txt"


def _status_of(response: Any) -> int:
    status = getattr(response, "status", None)
    if status is None:
        status = response.getcode()
    return int(status)


def _probe_size(url: str, opener: Callable[..., Any], timeout: float = 60.0) -> int:
    request = urllib.request.Request(url, headers={"Range": "bytes=0-0"})
    response = opener(request, timeout=timeout)
    try:
        headers = response.headers
        status = _status_of(response)
        content_range = headers.get("Content-Range") if headers is not None else None
        if content_range and "/" in content_range:
            total = content_range.rsplit("/", 1)[1].strip()
            if total == "*":
                raise RuntimeError("server did not report the archive size")
            return int(total)
        if status in (200, 206):
            length = headers.get("Content-Length") if headers is not None else None
            if length is not None:
                return int(length)
        raise RuntimeError(f"could not determine archive size (HTTP {status})")
    finally:
        close = getattr(response, "close", None)
        if close is not None:
            close()


class HttpRangeFile(io.RawIOBase):
    """Seekable read-only file backed by HTTP range requests."""

    def __init__(
        self,
        url: str,
        size: int,
        opener: Callable[..., Any] = urllib.request.urlopen,
        block_size: int = BLOCK_SIZE,
        timeout: float = 60.0,
        max_blocks: int = 16,
    ) -> None:
        super().__init__()
        if size < 0:
            raise ValueError("size must be non-negative")
        if block_size <= 0:
            raise ValueError("block_size must be positive")
        self.url = url
        self.size = int(size)
        self.opener = opener
        self.block_size = int(block_size)
        self.timeout = float(timeout)
        self.max_blocks = int(max_blocks)
        self._position = 0
        self._blocks: OrderedDict[int, bytes] = OrderedDict()
        self._request_count = 0

    @classmethod
    def open(
        cls,
        url: str,
        opener: Callable[..., Any] = urllib.request.urlopen,
        block_size: int = BLOCK_SIZE,
        timeout: float = 60.0,
        max_blocks: int = 16,
    ) -> "HttpRangeFile":
        size = _probe_size(url, opener, timeout=timeout)
        return cls(
            url,
            size,
            opener=opener,
            block_size=block_size,
            timeout=timeout,
            max_blocks=max_blocks,
        )

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def writable(self) -> bool:
        return False

    def tell(self) -> int:
        return self._position

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            new_position = int(offset)
        elif whence == io.SEEK_CUR:
            new_position = self._position + int(offset)
        elif whence == io.SEEK_END:
            new_position = self.size + int(offset)
        else:
            raise ValueError(f"invalid whence: {whence}")
        if new_position < 0:
            raise ValueError("negative seek position")
        self._position = new_position
        return self._position

    def _fetch_block(self, block_index: int) -> bytes:
        start = block_index * self.block_size
        if start >= self.size:
            return b""
        end = min(start + self.block_size, self.size) - 1
        request = urllib.request.Request(
            self.url, headers={"Range": f"bytes={start}-{end}"}
        )
        response = self.opener(request, timeout=self.timeout)
        self._request_count += 1
        try:
            status = _status_of(response)
            if status != 206:
                raise RuntimeError(f"expected HTTP 206 for range request, got {status}")
            data = response.read()
        finally:
            close = getattr(response, "close", None)
            if close is not None:
                close()
        expected = end - start + 1
        if len(data) != expected:
            raise IOError(f"short range read: expected {expected} bytes, got {len(data)}")
        return data

    def _get_block(self, block_index: int) -> bytes:
        if block_index in self._blocks:
            data = self._blocks.pop(block_index)
            self._blocks[block_index] = data
            return data
        data = self._fetch_block(block_index)
        if data:
            self._blocks[block_index] = data
            while len(self._blocks) > self.max_blocks:
                self._blocks.popitem(last=False)
        return data

    def read(self, size: int = -1) -> bytes:
        if self.closed:
            raise ValueError("I/O operation on closed file")
        if self._position >= self.size:
            return b""
        if size is None or size < 0:
            size = self.size - self._position
        size = min(int(size), self.size - self._position)
        if size == 0:
            return b""
        pieces: list[bytes] = []
        remaining = size
        while remaining > 0:
            block_index = self._position // self.block_size
            offset = self._position % self.block_size
            block = self._get_block(block_index)
            if not block or offset >= len(block):
                break
            take = min(remaining, len(block) - offset)
            pieces.append(block[offset : offset + take])
            self._position += take
            remaining -= take
        return b"".join(pieces)

    def readinto(self, buffer: Any) -> int:
        data = self.read(len(buffer))
        buffer[: len(data)] = data
        return len(data)

    def close(self) -> None:
        self._blocks.clear()
        super().close()


def _parts(name: str) -> list[str]:
    normalised = name.replace("\\", "/")
    return [part for part in PurePosixPath(normalised).parts if part not in ("", "/")]


def temperature_from_member(name: str) -> str | None:
    """Return the nominal temperature token of an archive member, if any."""
    parts = _parts(name)
    if not parts:
        return None
    for part in reversed(parts[:-1]):
        stripped = part.strip()
        if stripped in TARGET_TEMPERATURES:
            return stripped
        if stripped in ("n10C", "N10C"):
            return "-10C"
    base = parts[-1]
    for token in TARGET_TEMPERATURES:
        if base.startswith(token + "__"):
            return token
    match = re.search(r"(?<![0-9A-Za-z])(-10C|0C|25C)(?![0-9A-Za-z])", base)
    if match:
        return match.group(1)
    if re.search(r"(?<![0-9A-Za-z])n10C(?![0-9A-Za-z])", base):
        return "-10C"
    return None


def plan_downloads(member_names: list[str]) -> list[tuple[str, str]]:
    """Map selected archive members to output names."""
    selected: dict[str, str] = {}
    for name in member_names:
        if name.endswith("/"):
            continue
        parts = _parts(name)
        if not parts:
            continue
        base = parts[-1]
        if base == README_NAME:
            selected[name] = base
            continue
        if CELL not in parts[:-1]:
            continue
        temperature = temperature_from_member(name)
        if temperature not in TARGET_TEMPERATURES:
            continue
        if not any(base.startswith(cycle) for cycle in NEEDED_CYCLES):
            continue
        selected[name] = f"{temperature}__{base}"
    return sorted(selected.items(), key=lambda item: (item[1], item[0]))


def download(
    url: str,
    out_folder: Path,
    assume_yes: bool,
    opener: Callable[..., Any] = urllib.request.urlopen,
) -> int:
    reader = HttpRangeFile.open(url, opener=opener)
    print(f"Archive total size: {reader.size} bytes ({reader.size / 1_000_000:.1f} MB)")
    if not assume_yes:
        print("Refusing to download without --yes.", file=sys.stderr)
        reader.close()
        return 2
    try:
        with zipfile.ZipFile(reader) as archive:
            names = [info.filename for info in archive.infolist()]
            plan = plan_downloads(names)
            if not plan:
                print("No needed members found in the archive.", file=sys.stderr)
                return 1
            print(f"Needed members: {len(plan)}")
            out_folder.mkdir(parents=True, exist_ok=True)
            for member_name, output_name in plan:
                destination = out_folder / output_name
                if destination.exists():
                    print(f"skip existing {destination.name}")
                    continue
                info = archive.getinfo(member_name)
                destination.parent.mkdir(parents=True, exist_ok=True)
                temporary = destination.with_name(destination.name + ".part")
                try:
                    with archive.open(info) as source, open(temporary, "wb") as target:
                        shutil.copyfileobj(source, target, length=BLOCK_SIZE)
                    temporary.replace(destination)
                except Exception:
                    if temporary.exists():
                        temporary.unlink()
                    raise
                print(f"saved {destination.name} ({info.file_size} bytes)")
    finally:
        reader.close()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=ARCHIVE_URL, help="archive download URL")
    parser.add_argument(
        "--out",
        default="data/raw",
        help="output folder (default: data/raw)",
    )
    parser.add_argument(
        "--yes",
        action="store_true",
        help="confirm downloading the needed archive members",
    )
    args = parser.parse_args(argv)
    return download(args.url, Path(args.out), assume_yes=args.yes)


if __name__ == "__main__":
    raise SystemExit(main())
