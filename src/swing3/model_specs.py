"""How each model's files differ: time axis name, missing predictor groups, and its low-cloud file."""

from dataclasses import dataclass, field
from typing import NamedTuple


class CloudSpec(NamedTuple):
    variable: str  # low-cloud variable in the model's cloud file
    scale: float  # multiply by this to get percent
    # MIROC has no low-cloud variable: low cloud is the largest cloud fraction at pressures above this
    low_cloud_top_hpa: int | None = None
    remote_folder: str = ""  # folder of the raw cloud file on the research drive
    remote_pattern: str = ""  # filename pattern of the raw cloud file there


@dataclass(frozen=True)
class ModelSpec:
    name: str
    time_dim: str = "time"
    excluded_groups: frozenset[str] = field(default_factory=frozenset)
    cloud: CloudSpec | None = None
    cloud_decode_times: bool = True
    # how to read the cloud file's time axis (see clouds._fix_time)
    cloud_time_fix: str | None = None
    cloud_daily: bool = False  # cloud file is daily; averaged to monthly


MODEL_SPECS: dict[str, ModelSpec] = {
    spec.name: spec
    for spec in [
        ModelSpec("CAM5", excluded_groups=frozenset({"clouds"})),  # no cloud output
        ModelSpec(
            "CAM6",
            cloud=CloudSpec("CLDLOW", 100.0, remote_folder="CAM6", remote_pattern="*CLDLOW*"),
            cloud_time_fix="interval_start",
        ),
        ModelSpec(
            "ECHAM", cloud=CloudSpec("low_cld", 100.0, remote_folder="ECHAM6", remote_pattern="*low_cld*")
        ),
        ModelSpec(
            "GISS",
            cloud=CloudSpec("pcldl", 1.0, remote_folder="GISS", remote_pattern="*CloudCover*"),
            cloud_decode_times=False,
            cloud_time_fix="day_as_number",
        ),
        ModelSpec(
            "GSM",
            cloud=CloudSpec("tcdclcl", 1.0, remote_folder="GSM", remote_pattern="*CloudCover*"),
            cloud_decode_times=False,
            cloud_time_fix="months_since",
        ),
        ModelSpec(
            "LMDZ",
            time_dim="time_counter",
            cloud=CloudSpec("cldl", 100.0, remote_folder="LMDZ", remote_pattern="*CloudCover*"),
            cloud_daily=True,
        ),
        ModelSpec(
            "MIROC",
            cloud=CloudSpec(
                "cldfrc", 1.0, low_cloud_top_hpa=680, remote_folder="MIROC", remote_pattern="*CloudCover*"
            ),
            cloud_decode_times=False,
            cloud_time_fix="months_since",
        ),
    ]
}
