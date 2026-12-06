"""Dashboard endpoints for explicit, fingerprint-pinned worker onboarding."""

from typing import List, Optional, Literal
from urllib.parse import urlsplit
import asyncio
import ipaddress

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.exceptions import RequestValidationError
from fastapi.routing import APIRoute
from pydantic import BaseModel, Field, SecretStr, field_validator

from optimus.discover import DiscoveryError
from optimus.provisioning.manager import OnboardingError


class Selection(BaseModel):
    ips: List[str] = Field(min_length=1, max_length=16)


class EnrollmentNode(BaseModel):
    ip: str
    username: Optional[str] = Field(
        default=None, pattern=r"^[a-z_][a-z0-9_-]*\$?$", max_length=32
    )
    fingerprint: str = Field(min_length=10, max_length=120)
    trust: bool = False

    @field_validator("ip")
    @classmethod
    def valid_ip(cls, value):
        return str(ipaddress.IPv4Address(value))


class ProvisionRequest(BaseModel):
    nodes: List[EnrollmentNode] = Field(min_length=1, max_length=16)
    username: str = Field(pattern=r"^[a-z_][a-z0-9_-]*\$?$", max_length=32)
    password: Optional[SecretStr] = None
    same_sudo_password: bool = True
    sudo_password: Optional[SecretStr] = None
    # Deliberate take-over of workers that belonged to another controller:
    # detach their old NFS shares instead of refusing.
    replace_storage: bool = False


class MaintenancePlanRequest(BaseModel):
    action: Literal["reinitialize", "uninstall"]
    hostnames: List[str] = Field(default_factory=list, max_length=16)


class MaintenanceRequest(ProvisionRequest):
    action: Literal["reinitialize", "uninstall"]
    approval_token: str = Field(min_length=10, max_length=128)
    confirmation: str = Field(min_length=1, max_length=100)


def same_origin(request):
    origin = request.headers.get("origin")
    if request.headers.get("sec-fetch-site") in ("cross-site", "same-site"):
        raise HTTPException(
            403, "Onboarding requests must come from this dashboard origin."
        )
    if origin and urlsplit(origin).netloc != request.headers.get("host"):
        raise HTTPException(
            403, "Onboarding requests must come from this dashboard origin."
        )


def local_provisioning(request):
    same_origin(request)
    # SSH keys/agent can grant sudo access too. Keep the MVP's unauthenticated
    # dashboard from becoming a remotely callable provisioning service.
    try:
        local_client = bool(
            request.client and ipaddress.ip_address(request.client.host).is_loopback
        )
    except ValueError:
        local_client = False
    if not local_client or request.url.hostname not in (
        "localhost",
        "127.0.0.1",
        "::1",
    ):
        raise HTTPException(
            403,
            "Provision workers from the localhost dashboard on this PC, or through an SSH tunnel.",
        )


class PrivateValidationRoute(APIRoute):
    def get_route_handler(self):
        handler = super().get_route_handler()

        async def private_handler(request):
            try:
                return await handler(request)
            except RequestValidationError:
                # FastAPI's usual validation response can echo the entire input body.
                raise HTTPException(
                    422,
                    "Invalid onboarding request. Check node selection, usernames, fingerprints, and approval fields.",
                )

        return private_handler


def create_router(manager):
    router = APIRouter(prefix="/api/onboarding", route_class=PrivateValidationRoute)

    @router.get("/candidates")
    def candidates():
        return manager.snapshot()

    @router.post("/scan")
    async def scan(request: Request):
        same_origin(request)
        try:
            return await asyncio.to_thread(manager.scan)
        except DiscoveryError as exc:
            raise HTTPException(503, str(exc))
        except OnboardingError as exc:
            raise HTTPException(409, str(exc))

    @router.post("/inspect")
    async def inspect(body: Selection, request: Request):
        same_origin(request)
        try:
            return await asyncio.to_thread(manager.inspect, body.ips)
        except OnboardingError as exc:
            raise HTTPException(400, str(exc))

    @router.post("/provision", status_code=202)
    def provision(body: ProvisionRequest, request: Request):
        local_provisioning(request)
        try:
            return manager.start(body)
        except OnboardingError as exc:
            raise HTTPException(409, str(exc))

    @router.post("/maintenance/plan")
    async def maintenance_plan(body: MaintenancePlanRequest, request: Request):
        local_provisioning(request)
        try:
            return await asyncio.to_thread(
                manager.plan_maintenance, body.action, body.hostnames
            )
        except (OnboardingError, DiscoveryError, ValueError) as exc:
            raise HTTPException(409, str(exc))

    @router.post("/maintenance", status_code=202)
    def maintenance(body: MaintenanceRequest, request: Request):
        local_provisioning(request)
        try:
            return manager.start_maintenance(body)
        except OnboardingError as exc:
            raise HTTPException(409, str(exc))

    @router.get("/operations/{operation_id}")
    def operation(operation_id: str):
        try:
            return manager.operation(operation_id)
        except OnboardingError:
            raise HTTPException(404, "Provisioning operation not found.")

    @router.post("/operations/{operation_id}/nodes/{ip}/stop", status_code=202)
    async def stop_node(operation_id: str, ip: str, request: Request):
        local_provisioning(request)
        try:
            return await asyncio.to_thread(manager.stop_node, operation_id, ip)
        except OnboardingError as exc:
            raise HTTPException(
                404 if str(exc).startswith("Unknown operation") else 409, str(exc)
            )

    @router.get("/operations/{operation_id}/nodes/{ip}/log")
    def operation_log(operation_id: str, ip: str):
        try:
            path = manager.log_path(operation_id, ip)
            if not path.is_file():
                raise OnboardingError("No output has been recorded for this node yet.")
            return FileResponse(
                path, media_type="text/plain", filename=f"{ip}-installation.log"
            )
        except OnboardingError as exc:
            raise HTTPException(404, str(exc))

    return router
