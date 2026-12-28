import io
import zipfile
from pathlib import Path

from tools import fetch_data


class FakeResponse:
    def __init__(self, data: bytes, total: int, start: int, end: int) -> None:
        self._data = data
        self.status = 206
        self.headers = {
            "Content-Length": str(len(data)),
            "Content-Range": f"bytes {start}-{end}/{total}",
        }

    def read(self) -> bytes:
        return self._data

    def close(self) -> None:
        return None


class FakeOpener:
    def __init__(self, payload: bytes) -> None:
        self.payload = payload
        self.requests: list[tuple[int, int]] = []

    def __call__(self, request, timeout=60.0):
        del timeout
        header = request.get_header("Range")
        assert header is not None and header.startswith("bytes=")
        start_text, end_text = header[6:].split("-", 1)
        start = int(start_text)
        end = min(int(end_text), len(self.payload) - 1)
        self.requests.append((start, end))
        data = self.payload[start : end + 1]
        return FakeResponse(data, len(self.payload), start, end)


def _small_zip() -> tuple[bytes, str, bytes]:
    buffer = io.BytesIO()
    member = "m80/25C/8_C_20_Discharge_Charge_05-28-21_test.mat"
    content = (b"measurement-data-" * 5000) + b"end"
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(member, content)
        archive.writestr("m80/0C/6_HPPC_10-02-21_test.mat", b"not needed")
        archive.writestr("Readme-Description of Data.txt", b"readme text")
    return buffer.getvalue(), member, content


def test_http_range_file_reads_zip_through_fake_opener():
    payload, member, content = _small_zip()
    opener = FakeOpener(payload)
    reader = fetch_data.HttpRangeFile.open("https://example.test/archive", opener=opener)
    assert reader.size == len(payload)
    assert opener.requests[0] == (0, 0)
    with zipfile.ZipFile(reader) as archive:
        assert archive.read(member) == content
    reader.close()


def test_http_range_file_uses_bounded_readahead_blocks():
    payload, member, content = _small_zip()
    opener = FakeOpener(payload)
    reader = fetch_data.HttpRangeFile(
        "https://example.test/archive",
        len(payload),
        opener=opener,
        block_size=1024,
    )
    with zipfile.ZipFile(reader) as archive:
        assert archive.read(member) == content
    assert opener.requests
    for start, end in opener.requests:
        assert end - start + 1 <= 1024
    reader.close()


def test_plan_downloads_selects_needed_members_and_names():
    names = [
        "m80/25C/8_C_20_Discharge_Charge_05-28-21_07.56 Tesla_25C_Cher.mat",
        "m80/0C/10_REORDERED1_10-10-21_20.14 Tesla_0C_DriveCycles_Ch1.mat",
        "m80/-10C/30_HWGRADE1_11-17-21_12.13 Tesla_n10C_DriveCycles_Ch1.mat",
        "m80/25C/6_HPPC_05-27-21_01.23 Tesla_25C_Cher.mat",
        "m80/-20C/10_REORDERED1_10-10-21_test.mat",
        "m1000/25C/10_REORDERED1_06-06-21_12.48 Tesla_25C_DriveCycles_Ch4.mat",
        "m448-N/0C/12_REORDERED2_10-11-21_12.16 Tesla_0C_DriveCycles_Ch3.mat",
        "Readme-Description of Data.txt",
    ]
    plan = fetch_data.plan_downloads(names)
    outputs = {output for _, output in plan}
    assert outputs == {
        "25C__8_C_20_Discharge_Charge_05-28-21_07.56 Tesla_25C_Cher.mat",
        "0C__10_REORDERED1_10-10-21_20.14 Tesla_0C_DriveCycles_Ch1.mat",
        "-10C__30_HWGRADE1_11-17-21_12.13 Tesla_n10C_DriveCycles_Ch1.mat",
        "Readme-Description of Data.txt",
    }


def test_download_refuses_without_yes_and_skips_existing(tmp_path: Path, capsys):
    payload, member, content = _small_zip()
    opener = FakeOpener(payload)
    code = fetch_data.download(
        "https://example.test/archive", tmp_path, assume_yes=False, opener=opener
    )
    assert code == 2
    output = capsys.readouterr()
    assert output.out.startswith("Archive total size:")
    assert not any(tmp_path.iterdir())

    code = fetch_data.download(
        "https://example.test/archive", tmp_path, assume_yes=True, opener=opener
    )
    assert code == 0
    saved = tmp_path / "25C__8_C_20_Discharge_Charge_05-28-21_test.mat"
    assert saved.read_bytes() == content
    assert (tmp_path / "Readme-Description of Data.txt").exists()
    assert not (tmp_path / "0C__6_HPPC_10-02-21_test.mat").exists()

    before = len(opener.requests)
    code = fetch_data.download(
        "https://example.test/archive", tmp_path, assume_yes=True, opener=opener
    )
    assert code == 0
    after_requests = opener.requests[before:]
    assert len(after_requests) <= 4
    assert saved.read_bytes() == content
