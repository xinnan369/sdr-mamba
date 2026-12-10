"""Verify the two frozen wheel archives without importing or installing them."""

import argparse
from email import policy
from email.parser import BytesParser
import hashlib
import json
from pathlib import Path
import struct
from zipfile import ZipFile


FILES = (
    ("mamba_ssm-2.2.4+cu11torch2.3cxx11abiFALSE-cp310-cp310-linux_x86_64.whl",
     "mamba-ssm", "2.2.4", 342774562, None, "linux_x86_64"),
    ("triton-2.3.1-cp310-cp310-manylinux_2_17_x86_64.manylinux2014_x86_64.whl",
     "triton", "2.3.1", 168055249, "3c84595cbe5e546b1b290d2a58b1494df5a2ef066dd890655e5b8a8a92205c33",
     "manylinux"),
)
SOURCE_SHA = {
    "mamba_ssm/modules/mamba2.py": "605e4439ff0baec8d8acaf4a191d9f0570eea9900065a065909124c472b08707",
    "mamba_ssm/ops/triton/ssd_combined.py": "3717ba118605d9a5c9271d9195e2168c55b82242adcd46b143d3d9918f7c72ba",
    "mamba_ssm/ops/triton/layernorm_gated.py": "eb6252e247b90f1c8a75946efbc1a221e0c4da701b6757ddae49f3495cf7a42f",
}


def headers(wheel, suffix):
    member, = [name for name in wheel.namelist() if name.endswith(suffix)]
    return BytesParser(policy=policy.default).parsebytes(wheel.read(member))


def check(path, filename, project, version, expected_size, expected_hash, platform):
    if path.stat().st_size != expected_size:
        raise ValueError(f"{filename}: unexpected file size")
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for data in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(data)
    digest = checksum.hexdigest()
    if expected_hash is not None and digest != expected_hash:
        raise ValueError(f"{filename}: publisher hash mismatch")
    with ZipFile(path) as wheel:
        members = wheel.namelist()
        if len(set(members)) != len(members) or wheel.testzip() is not None:
            raise ValueError(f"{filename}: duplicate ZIP member or failed CRC")
        metadata = headers(wheel, ".dist-info/METADATA")
        tags = headers(wheel, ".dist-info/WHEEL").get_all("Tag", [])
        if metadata["Name"].lower().replace("_", "-") != project or metadata["Version"].split("+")[0] != version:
            raise ValueError(f"{filename}: unexpected project or version")
        if not any(t.startswith("cp310-cp310-") and platform in t and t.endswith("x86_64") for t in tags):
            raise ValueError(f"{filename}: unexpected WHEEL tag")
        libraries = []
        for member in members:
            if not member.endswith(".so"):
                continue
            with wheel.open(member) as stream:
                header = stream.read(20)
            if header[:6] != b"\x7fELF\x02\x01" or struct.unpack_from("<H", header, 18)[0] != 62:
                raise ValueError(f"{filename}: unexpected native ELF {member}")
            libraries.append(member)
        if not libraries:
            raise ValueError(f"{filename}: no native ELF members")
        source_hashes = {member: hashlib.sha256(wheel.read(member)).hexdigest()
                         for member in SOURCE_SHA} if project == "mamba-ssm" else {}
        if source_hashes and source_hashes != SOURCE_SHA:
            raise ValueError(f"{filename}: pinned public source mismatch")
        return {
            "filename": filename, "observed_bytes": expected_size, "observed_sha256": digest,
            "publisher_sha256": expected_hash, "publisher_hash_check": "PASS" if expected_hash else "NOT_PUBLISHED",
            "zip_crc": "PASS", "name": metadata["Name"], "version": metadata["Version"],
            "requires_python": metadata["Requires-Python"], "requires_dist": metadata.get_all("Requires-Dist", []),
            "tags": tags, "elf64_x86_64": libraries, "pinned_source_hashes": source_hashes,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheelhouse", type=Path)
    parser.add_argument("--package", choices=("mamba-ssm", "triton"), help="Verify only the selected wheel")
    parser.add_argument("--promote", action="store_true", help="Rename verified .part archives to final wheel files")
    args = parser.parse_args()
    evidence, promotions = [], []
    for spec in FILES:
        if args.package and spec[1] != args.package:
            continue
        final = args.wheelhouse / spec[0]
        partial = final.with_suffix(".whl.part")
        path = final if final.is_file() else partial
        evidence.append(check(path, *spec))
        if path == partial:
            promotions.append((partial, final))
    if args.promote:
        for partial, final in promotions:
            if final.exists():
                raise FileExistsError(final)
            partial.rename(final)
    print(json.dumps(evidence, indent=2))


if __name__ == "__main__":
    main()
