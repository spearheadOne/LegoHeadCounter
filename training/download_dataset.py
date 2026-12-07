import ssl
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile, is_zipfile

import certifi

DATASET_URL = "https://www.kaggle.com/api/v1/datasets/download/datasciencedonut/lego-minifigures"


def has_extracted_dataset(directory: Path) -> bool:
    """Recognize the expected Kaggle files when the ZIP is unavailable."""
    image_dirs = (directory / "raw_images", directory / "modified_images" / "modified_images")
    backgrounds = directory / "background_images"
    return (
        (directory / "features.csv").is_file()
        and all((backgrounds / f"{index}.jpg").is_file() for index in range(1, 9))
        and all(
            (image_dir / f"{index:03d}.jpg").is_file()
            for image_dir in image_dirs
            for index in range(116)
        )
    )


def download_dataset() -> Path:
    """Download and extract the Kaggle dataset, returning its directory."""
    data_dir = Path(__file__).resolve().parent / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    destination = data_dir / "lego_minifigures.zip"
    extract_dir = data_dir / "lego_minifigures"

    if not is_zipfile(destination):
        if has_extracted_dataset(extract_dir):
            return extract_dir

        context = ssl.create_default_context(cafile=certifi.where())
        downloaded = 0

        with TemporaryDirectory(dir=data_dir) as temp_dir:
            partial = Path(temp_dir) / destination.name
            with urlopen(DATASET_URL, context=context, timeout=60) as response:
                with partial.open("wb") as file:
                    while chunk := response.read(1024 * 1024):
                        file.write(chunk)
                        downloaded += len(chunk)
                        print(f"\rDownloaded {downloaded / 1024**2:.1f} MiB",
                              end="", flush=True)
            print()

            if not is_zipfile(partial):
                raise ValueError("Kaggle did not return a complete ZIP archive")
            partial.replace(destination)

    with ZipFile(destination) as archive:
        entries = []
        for entry in archive.infolist():
            path = extract_dir / entry.filename
            if entry.is_dir():
                if not path.is_dir():
                    entries.append(entry)
            elif not path.is_file() or path.stat().st_size != entry.file_size:
                entries.append(entry)

        for index, entry in enumerate(entries, start=1):
            archive.extract(entry, extract_dir)
            print(f"\rExtracted {index}/{len(entries)}", end="", flush=True)
        if entries:
            print()

    return extract_dir

if __name__ == "__main__":
    print(f"Dataset ready in {download_dataset()}")
