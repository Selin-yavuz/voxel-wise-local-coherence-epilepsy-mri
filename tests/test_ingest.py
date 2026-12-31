"""Exercise both input paths without any participant data."""

import subprocess
import sys
import os
from pathlib import Path
import shutil
import numpy as np
import pandas as pd
import nibabel as nib
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import generate_uid, MRImageStorage, ExplicitVRLittleEndian

PROJECT = Path(__file__).resolve().parents[1]


def make_series(folder):
    folder.mkdir(parents=True)
    series, study = generate_uid(), generate_uid()
    for z in range(6):
        path = folder / f"{z}.dcm"
        meta = FileMetaDataset()
        meta.MediaStorageSOPClassUID = MRImageStorage
        meta.MediaStorageSOPInstanceUID = generate_uid()
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        ds = FileDataset(str(path), {}, file_meta=meta, preamble=bytes(128))
        ds.SOPClassUID = MRImageStorage
        ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
        ds.StudyInstanceUID = study
        ds.SeriesInstanceUID = series
        ds.SeriesNumber = 1
        ds.SeriesDescription = "test"
        ds.Modality = "MR"
        ds.Manufacturer = "Example"
        ds.ManufacturerModelName = "Synthetic"
        ds.ImageType = ["ORIGINAL", "PRIMARY", "M"]
        ds.InstanceNumber = z + 1
        ds.ImagePositionPatient = [0, 0, 5 * z]
        ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
        ds.PixelSpacing = [1, 1]
        ds.SliceThickness = 5
        ds.Rows = ds.Columns = 24
        ds.BitsStored = ds.BitsAllocated = 16
        ds.HighBit = 15
        ds.PixelRepresentation = 0
        ds.SamplesPerPixel = 1
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.PixelData = (np.arange(24 * 24, dtype=np.uint16) + z).tobytes()
        ds.save_as(str(path))


def test_dicom_and_nifti_only(tmp_path):
    shutil.copytree(PROJECT / "config", tmp_path / "config")
    (tmp_path / "pyproject.toml").touch()
    env = dict(os.environ, PYTHONPATH=str(PROJECT / "src"))
    env.pop("VIC_DATA_DIR", None)
    env.pop("VIC_OUTPUTS_DIR", None)
    make_series(tmp_path / "data/dicom_data/patients/example/t1_tra")
    command = [sys.executable, str(PROJECT / "scripts/run_step1_ingest_dicom.py")]
    subprocess.run(command, env=env, cwd=tmp_path, check=True)
    path = tmp_path / "data/ordered_data/patients/t1_tra/P001.nii.gz"
    assert nib.load(path).shape == (24, 24, 6)
    assert (
        pd.read_excel(tmp_path / "outputs/tables/mri_info.xlsx").ModelName.item()
        == "Synthetic"
    )
    (tmp_path / "data/dicom_data").rename(tmp_path / "backup")
    (tmp_path / "data/ordered_data").rename(tmp_path / "original")
    (tmp_path / "outputs").rename(tmp_path / "first_outputs")
    subprocess.run([*command, "--no-convert"], env=env, cwd=tmp_path, check=True)
    assert (
        path.read_bytes()
        == (tmp_path / "original/patients/t1_tra/P001.nii.gz").read_bytes()
    )
    subprocess.run(
        [sys.executable, str(PROJECT / "scripts/run_step2_skullstrip_cmds.py")],
        cwd=tmp_path,
        env=env,
        check=True,
    )
    assert "--no-csf" in (tmp_path / "outputs/skullstrip_commands.sh").read_text()
