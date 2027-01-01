"""Runner identity and readiness shared by registration and live heartbeats."""

import socket
from dataclasses import dataclass
from typing import Any, Dict, Optional

from infergrade import transport
from infergrade.admission import admission_heartbeat_metadata
from infergrade.cuda_device_policy import policy_heartbeat_metadata
from infergrade.cuda_job_choices import heartbeat_metadata as choice_heartbeat_metadata
from infergrade.local_paths import report_without_local_folders


@dataclass(frozen=True, repr=False)
class RunnerStatus:
    """Keep the startup diagnostics, but refresh admission and GPU choices on each report."""

    api_url: str
    worker_id: str
    api_token: Optional[str]
    hostname: Optional[str]
    provider_id: Optional[str]
    instance_type_id: Optional[str]
    snapshot: Dict[str, Any]

    def fields(self, message: Optional[str] = None) -> Dict[str, Any]:
        """Build the common fields sent to both Hub runner endpoints."""
        metadata = admission_heartbeat_metadata({"message": report_without_local_folders(message)} if message else None)
        metadata = policy_heartbeat_metadata(metadata)
        return {
            "runner_id": self.worker_id,
            "api_token": self.api_token,
            "hostname": self.hostname or socket.gethostname(),
            "provider_id": self.provider_id,
            "instance_type_id": self.instance_type_id,
            "environment": self.snapshot.get("environment"),
            "contract": self.snapshot.get("contract"),
            "diagnostics": report_without_local_folders(self.snapshot.get("diagnostics")),
            "metadata": choice_heartbeat_metadata(metadata),
        }

    def report_job(self, message: str, run_id: Optional[str] = None) -> None:
        """Update machine presence only for jobs with a runner session."""
        if self.api_token:
            transport.heartbeat_runner(
                self.api_url,
                status="busy" if run_id is not None else "listening",
                current_run_id=run_id,
                **self.fields(message),
            )
