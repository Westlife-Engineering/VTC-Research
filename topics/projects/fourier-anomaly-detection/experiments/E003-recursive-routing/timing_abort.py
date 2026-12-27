"""Reject only previously fatal health readings, immediately after evidence is saved."""
from health import HealthError,REJECT


def fail_on_flag(v):
    if v["reasons"]&REJECT:
        raise HealthError("instantaneous hardware, thermal or power-brake flag",
                          uuid=v["uuid"],pid=v["pid"],index=v["index"],seq=v["seq"],
                          reasons=v["reasons"],flags=1,first_flag=v["seq"],samples=v["seq"]+1,
                          interrupted=True,temperature=v["temperature"])
