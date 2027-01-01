"""Force/torque overload, slip and damage tracking for simulated contacts.

The monitor is intentionally deterministic and lightweight: the physics engine
feeds it per-body contact forces/torques every call that queries telemetry.
Limits come from scene metadata (``force_limit_N__<body>`` /
``force_fragile_N__<body>`` / ``force_torque_limit_Nm__<body>`` custom
numerics) or an explicit mapping.  Bodies without a declared limit fall back
to conservative defaults by category/name (connectors/PCBs ~30 N, fragile
glass/ceramic ~12 N, general ~45 N) so damage telemetry is always bounded.

Damage is a *simulation state*, not a cosmetic label: exceeding the break
threshold or sustaining overload applies a physical consequence (friction
reduction and a recorded fault) so a policy sees the task fail and must
recover; ``reset()`` restores the initial state.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

# Conservative default thresholds in newtons (engineering estimates).
DEFAULT_FORCE_N = 45.0
FRAGILE_FORCE_N = 12.0
CONNECTOR_FORCE_N = 30.0
ELECTRONIC_FORCE_N = 25.0
DEFAULT_TORQUE_NM = 3.0


def default_limit_for_body(body: str) -> dict[str, float]:
    """Return conservative default force/torque limits for a body name."""
    b = body.lower()
    if any(k in b for k in ("glass", "mug", "cup", "vial", "bowl", "plate", "ceramic", "screen", "phone")):
        return {"max_force_n": FRAGILE_FORCE_N, "fragile_force_n": FRAGILE_FORCE_N * 1.4, "max_torque_nm": 0.6}
    if any(
        k in b
        for k in (
            "board",
            "pcb",
            "cpu",
            "ram",
            "ssd",
            "nvme",
            "chip",
            "connector",
            "plug",
            "usb",
            "jack",
            "port",
            "hub",
            "charger",
            "case",
            "lid",
        )
    ):
        return {"max_force_n": CONNECTOR_FORCE_N, "fragile_force_n": CONNECTOR_FORCE_N * 1.35, "max_torque_nm": 2.0}
    if any(k in b for k in ("electronic", "switch", "button", "breaker", "terminal", "screw")):
        return {"max_force_n": ELECTRONIC_FORCE_N, "fragile_force_n": ELECTRONIC_FORCE_N * 1.4, "max_torque_nm": 4.0}
    return {
        "max_force_n": DEFAULT_FORCE_N,
        "fragile_force_n": DEFAULT_FORCE_N * 1.4,
        "max_torque_nm": DEFAULT_TORQUE_NM,
    }


@dataclass
class _BodyState:
    limit_force_n: float
    break_force_n: float
    limit_torque_nm: float
    peak_force_n: float = 0.0
    peak_torque_nm: float = 0.0
    overload_duration_s: float = 0.0
    overload_energy: float = 0.0
    overloaded: bool = False
    slip: bool = False
    damaged: bool = False
    fracture_code: str | None = None
    events: list[dict[str, Any]] = field(default_factory=list)
    friction_scale: float = 1.0


class ForceMonitor:
    """Tracks force/torque overload, slip and damage state across contacts.

    Args:
        body_limits: Mapping ``body_name -> {max_force_n, fragile_force_n,
            max_torque_nm}``.  Missing bodies use :func:`default_limit_for_body`.
    """

    def __init__(self, body_limits: dict[str, dict[str, float]] | None = None):
        self.body_limits = dict(body_limits or {})
        self._states: dict[str, _BodyState] = {}
        self._slip_bodies: set[str] = set()
        self._active_slip_bodies: set[str] = set()
        self._global_overload = False

    def _limit(self, body: str) -> dict[str, float]:
        d = default_limit_for_body(body)
        if body in self.body_limits:
            d.update({k: float(v) for k, v in self.body_limits[body].items() if isinstance(v, (int, float))})
        return d

    def _state(self, body: str) -> _BodyState:
        st = self._states.get(body)
        if st is None:
            lim = self._limit(body)
            lf = float(lim.get("max_force_n", DEFAULT_FORCE_N))
            bf = float(lim.get("fragile_force_n", lf * 1.4))
            st = _BodyState(
                limit_force_n=lf, break_force_n=bf, limit_torque_nm=float(lim.get("max_torque_nm", DEFAULT_TORQUE_NM))
            )
            self._states[body] = st
        return st

    @property
    def overloaded(self) -> bool:
        """Whether any contact has exceeded its limit since the last reset."""
        return self._global_overload

    def reset(self) -> None:
        """Clear accumulated overload/slip/damage state (scene reset)."""
        self._states.clear()
        self._slip_bodies.clear()
        self._active_slip_bodies.clear()
        self._global_overload = False

    def evaluate(self, contacts: list[dict[str, Any]], dt: float = 0.001) -> dict[str, Any]:
        """Update state from per-contact force/torque samples.

        Args:
            contacts: List of ``{"body": str, "force_n": float, "torque_nm":
                float?, "slip": bool?}`` samples for the current step.
            dt: Duration represented by the samples (seconds).

        Returns:
            Current telemetry summary (also stored for later queries).
        """
        dt = max(0.0, float(dt))
        active_slip: set[str] = set()
        for c in contacts or []:
            body = str(c.get("body") or "")
            if (
                not body
                or body.startswith(("world", "floor"))
                or "__" in body
                and body.split("__")[0] in ("left", "right")
            ):
                continue
            force = max(0.0, float(c.get("force_n") or 0.0))
            torque = max(0.0, float(c.get("torque_nm") or 0.0))
            st = self._state(body)
            st.peak_force_n = max(st.peak_force_n, force)
            st.peak_torque_nm = max(st.peak_torque_nm, torque)
            if force > st.limit_force_n or torque > st.limit_torque_nm:
                st.overloaded = True
                self._global_overload = True
                if force > st.limit_force_n:
                    st.overload_duration_s += dt
                    st.overload_energy += (force - st.limit_force_n) * dt
            # Slip is reported when the contact itself flags relative motion
            # between the grasped body and the arm/finger (micro-slide), or an
            # explicit slip marker/contact tangent spikes at high force.
            slip_flag = bool(
                c.get("slip")
                or c.get("relative_motion")
                or (force >= 0.8 * st.limit_force_n and c.get("relative_motion", False))
            )
            if slip_flag and force > 0.01:
                st.slip = True
                self._slip_bodies.add(body)
                active_slip.add(body)
                st.events.append(
                    {
                        "code": "slip_detected",
                        "body": body,
                        "force_n": round(force, 3),
                        "slip_velocity_m_s": round(float(c.get("slip_velocity_m_s") or 0.0), 4),
                        "friction_ratio": round(float(c.get("friction_ratio") or 0.0), 3),
                    }
                )
                if len(st.events) > 32:
                    st.events = st.events[-32:]
            # Damage if peak exceeds break threshold, sustained overload > 80 ms
            # or accumulated overload energy exceeds the limit*0.15 J bound.
            if not st.damaged:
                code = None
                if force >= st.break_force_n:
                    code = "overforce_fracture"
                elif torque > st.limit_torque_nm * 1.25:
                    code = "overtorque_fracture"
                elif st.overload_duration_s >= 0.08:
                    code = "overforce_sustained"
                elif st.overload_energy >= st.limit_force_n * 0.15:
                    code = "overforce_energy"
                if code:
                    st.damaged = True
                    st.fracture_code = code
                    st.friction_scale = 0.25
                    st.events.append(
                        {
                            "code": code,
                            "body": body,
                            "force_n": round(force, 3),
                            "torque_nm": round(torque, 3),
                            "peak_force_n": round(st.peak_force_n, 3),
                            "limit_force_n": st.limit_force_n,
                        }
                    )
        self._active_slip_bodies = active_slip
        return self.get_state()

    def peak_summary(self) -> dict[str, Any]:
        """Peak force of every touched body against its limit, for scoring how much too hard it was pressed.

        Unlike :meth:`get_state` this includes bodies that stayed under their limit: pressing at
        90% of the limit every time is safe, at 150% it is not, and both must show before damage.
        """
        bodies: dict[str, Any] = {}
        for body, st in self._states.items():
            if st.peak_force_n <= 0:
                continue
            bodies[body] = {
                "peak_force_n": round(st.peak_force_n, 4),
                "limit_force_n": st.limit_force_n,
                "ratio": round(st.peak_force_n / st.limit_force_n, 4) if st.limit_force_n > 0 else 0.0,
                "overloaded": st.overloaded,
                "damaged": st.damaged,
            }
        return {
            "max_ratio": max((b["ratio"] for b in bodies.values()), default=0.0),
            "bodies": bodies,
        }

    def friction_scale_for(self, body: str) -> float:
        """Friction multiplier for a damaged body (1.0 healthy, 0.25 damaged)."""
        st = self._states.get(body)
        return float(st.friction_scale) if st else 1.0

    def damaged_bodies(self) -> dict[str, dict[str, Any]]:
        """Mapping of damaged bodies to their fault details."""
        out = {}
        for body, st in self._states.items():
            if st.damaged:
                out[body] = {
                    "fault_code": st.fracture_code,
                    "peak_force_n": round(st.peak_force_n, 3),
                    "limit_force_n": st.limit_force_n,
                    "events": list(st.events),
                }
        return out

    def get_state(self) -> dict[str, Any]:
        """Return JSON-serialisable force/overload/damage telemetry summary."""
        events: list[dict[str, Any]] = []
        overloaded_bodies: dict[str, Any] = {}
        for body, st in self._states.items():
            events.extend(st.events)
            if st.overloaded or st.slip or st.damaged:
                overloaded_bodies[body] = {
                    "peak_force_n": round(st.peak_force_n, 3),
                    "peak_torque_nm": round(st.peak_torque_nm, 3),
                    "limit_force_n": st.limit_force_n,
                    "limit_torque_nm": st.limit_torque_nm,
                    "overloaded": st.overloaded,
                    "slip": st.slip,
                    "damaged": st.damaged,
                    "fault_code": st.fracture_code,
                    "overload_duration_s": round(st.overload_duration_s, 4),
                    "friction_scale": round(st.friction_scale, 3),
                    "events": list(st.events),
                }
        damaged = self.damaged_bodies()
        fault_codes = sorted({v["fault_code"] for v in damaged.values() if v.get("fault_code")})
        return {
            "overload": bool(self._global_overload),
            "slip": bool(self._slip_bodies),
            "slip_bodies": sorted(self._slip_bodies),
            "active_slip": bool(self._active_slip_bodies),
            "active_slip_bodies": sorted(self._active_slip_bodies),
            "damaged": bool(damaged),
            "damage": {
                "damaged": bool(damaged),
                "bodies": damaged,
                "fault_code": fault_codes[0] if fault_codes else None,
                "fault_codes": fault_codes,
                "events": events,
            },
            "bodies": overloaded_bodies,
            "limits_configured": {b: {k: float(v) for k, v in vals.items()} for b, vals in self.body_limits.items()},
            "note": (
                "Thresholds are engineering estimates; damage is a simulation state "
                "(friction reduced, fault recorded), not a material model."
            ),
        }
