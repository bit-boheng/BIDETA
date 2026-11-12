from __future__ import annotations

import io
import os
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


SAMPLE_RE = re.compile(
    r"^(?P<root>.+)/(?P<split>train_set|val_set)/sensor_(?P<sensor>\d{4})/"
    r"samples/class_(?P<class_id>\d{4})/(?P<sample>\d{4})\.png$"
)
CALIBRATION_RE = re.compile(
    r"^(?P<root>.+)/(?P<split>train_set|val_set)/sensor_(?P<sensor>\d{4})/"
    r"calibration/(?P<sample>\d{4})\.png$"
)


@dataclass(frozen=True)
class SampleRecord:
    member: str
    sensor: int
    class_id: int
    sample_id: int


def read_zip_manifest(zip_path: str | Path) -> tuple[list[SampleRecord], list[dict]]:
    samples: list[SampleRecord] = []
    calibrations: list[dict] = []
    with zipfile.ZipFile(zip_path) as archive:
        for member in archive.namelist():
            match = SAMPLE_RE.match(member)
            if match:
                samples.append(
                    SampleRecord(
                        member=member,
                        sensor=int(match.group("sensor")),
                        class_id=int(match.group("class_id")),
                        sample_id=int(match.group("sample")),
                    )
                )
                continue
            match = CALIBRATION_RE.match(member)
            if match:
                calibrations.append(
                    {
                        "member": member,
                        "split": match.group("split"),
                        "sensor": int(match.group("sensor")),
                        "sample_id": int(match.group("sample")),
                    }
                )
    return samples, calibrations


def make_preprocess(mean: Sequence[float], std: Sequence[float]):
    return transforms.Compose(
        [
            transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )


class SITRZipDataset(Dataset):
    """Read official SITR samples directly from the ZIP without extracting 140k files."""

    def __init__(
        self,
        zip_path: str | Path,
        split: str,
        sensors: Sequence[int],
        classes: Sequence[int],
        mean: Sequence[float],
        std: Sequence[float],
    ) -> None:
        if split not in {"train_set", "val_set"}:
            raise ValueError(f"Unsupported split: {split}")
        self.zip_path = str(zip_path)
        self.split = split
        self.sensors = set(int(value) for value in sensors)
        self.classes = [int(value) for value in classes]
        self.class_to_label = {class_id: idx for idx, class_id in enumerate(self.classes)}
        self.transform = make_preprocess(mean, std)
        self._archive: zipfile.ZipFile | None = None
        self._archive_pid: int | None = None
        prefix = f"classification_dataset/{split}/"
        records: list[SampleRecord] = []
        with zipfile.ZipFile(self.zip_path) as archive:
            for member in archive.namelist():
                if not member.startswith(prefix):
                    continue
                match = SAMPLE_RE.match(member)
                if match is None:
                    continue
                sensor = int(match.group("sensor"))
                class_id = int(match.group("class_id"))
                if sensor in self.sensors and class_id in self.class_to_label:
                    records.append(
                        SampleRecord(
                            member=member,
                            sensor=sensor,
                            class_id=class_id,
                            sample_id=int(match.group("sample")),
                        )
                    )
        self.records = sorted(
            records, key=lambda item: (item.sensor, item.class_id, item.sample_id)
        )

    def __len__(self) -> int:
        return len(self.records)

    def _get_archive(self) -> zipfile.ZipFile:
        pid = os.getpid()
        if self._archive is None or self._archive_pid != pid:
            if self._archive is not None:
                self._archive.close()
            self._archive = zipfile.ZipFile(self.zip_path)
            self._archive_pid = pid
        return self._archive

    def __getitem__(self, index: int):
        record = self.records[index]
        payload = self._get_archive().read(record.member)
        with Image.open(io.BytesIO(payload)) as image:
            tensor = self.transform(image.convert("RGB"))
        return {
            "image": tensor,
            "label": torch.tensor(self.class_to_label[record.class_id], dtype=torch.long),
            "class_id": torch.tensor(record.class_id, dtype=torch.long),
            "sensor": torch.tensor(record.sensor, dtype=torch.long),
            "sample_id": torch.tensor(record.sample_id, dtype=torch.long),
        }

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_archive"] = None
        state["_archive_pid"] = None
        return state


class SITRCalibrationZipDataset(Dataset):
    """Read the dedicated, non-task sensor calibration frames from the archive.

    Calibration frame 0000 is the no-contact background. Frames 0001--0018 are
    the sphere/cube contacts used by the official SITR protocol.  Some sensors
    contain extra files; callers can explicitly cap ``sample_ids`` to avoid
    silently changing the protocol.
    """

    def __init__(
        self,
        zip_path: str | Path,
        split: str,
        sensors: Sequence[int],
        mean: Sequence[float],
        std: Sequence[float],
        sample_ids: Sequence[int] = tuple(range(19)),
    ) -> None:
        if split not in {"train_set", "val_set"}:
            raise ValueError(f"Unsupported split: {split}")
        self.zip_path = str(zip_path)
        self.split = split
        self.sensors = set(int(value) for value in sensors)
        self.sample_ids = set(int(value) for value in sample_ids)
        self.transform = make_preprocess(mean, std)
        self._archive: zipfile.ZipFile | None = None
        self._archive_pid: int | None = None
        prefix = f"classification_dataset/{split}/"
        records: list[SampleRecord] = []
        with zipfile.ZipFile(self.zip_path) as archive:
            for member in archive.namelist():
                if not member.startswith(prefix):
                    continue
                match = CALIBRATION_RE.match(member)
                if match is None:
                    continue
                sensor = int(match.group("sensor"))
                sample_id = int(match.group("sample"))
                if sensor in self.sensors and sample_id in self.sample_ids:
                    records.append(
                        SampleRecord(
                            member=member,
                            sensor=sensor,
                            class_id=-1,
                            sample_id=sample_id,
                        )
                    )
        self.records = sorted(records, key=lambda item: (item.sensor, item.sample_id))

    def __len__(self) -> int:
        return len(self.records)

    def _get_archive(self) -> zipfile.ZipFile:
        pid = os.getpid()
        if self._archive is None or self._archive_pid != pid:
            if self._archive is not None:
                self._archive.close()
            self._archive = zipfile.ZipFile(self.zip_path)
            self._archive_pid = pid
        return self._archive

    def __getitem__(self, index: int):
        record = self.records[index]
        payload = self._get_archive().read(record.member)
        with Image.open(io.BytesIO(payload)) as image:
            tensor = self.transform(image.convert("RGB"))
        return {
            "image": tensor,
            "sensor": torch.tensor(record.sensor, dtype=torch.long),
            "sample_id": torch.tensor(record.sample_id, dtype=torch.long),
        }

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_archive"] = None
        state["_archive_pid"] = None
        return state
