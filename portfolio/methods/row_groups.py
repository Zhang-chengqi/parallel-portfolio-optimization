"""Canonical row groups for the complete full5 QP."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class RowGroup:
    name: str
    start: int
    stop: int

    @property
    def count(self) -> int:
        return self.stop - self.start


@dataclass(frozen=True)
class Full5RowGroups:
    constraints_1: RowGroup
    constraints_2: RowGroup
    constraints_3: RowGroup
    s_equalties: RowGroup
    q_equalties: RowGroup
    path_l1: RowGroup
    pair_l1: RowGroup
    downside: RowGroup
    global_budget: RowGroup | None
    nonnegative: RowGroup

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


def full5_row_groups(prob) -> Full5RowGroups:
    """Return the canonical row ranges used by ``build_full5``."""
    n = int(prob["n_assets"])
    periods = int(prob["N"])
    pairs = int(prob["Pairs"])
    nv = int(prob["n"])
    nonneg_start = int(prob["layout"]["s_plus"])
    n_nonnegative = nv - nonneg_start

    cursor = 0
    constraints_1 = RowGroup("constraints_1", cursor, cursor + periods * n)
    cursor = constraints_1.stop
    constraints_2 = RowGroup("constraints_2", cursor, cursor + n)
    cursor = constraints_2.stop
    constraints_3 = RowGroup("constraints_3", cursor, cursor + n)
    cursor = constraints_3.stop
    s_equalties = RowGroup("s_equalties", cursor, cursor + periods * n)
    cursor = s_equalties.stop
    q_equalties = RowGroup("q_equalties", cursor, cursor + periods * pairs)
    cursor = q_equalties.stop
    path_l1 = RowGroup("path_l1", cursor, cursor + periods)
    cursor = path_l1.stop
    pair_l1 = RowGroup("pair_l1", cursor, cursor + periods)
    cursor = pair_l1.stop
    downside = RowGroup("downside", cursor, cursor + periods * n)
    cursor = downside.stop
    global_budget = None
    if prob.get("global_budget") is not None:
        global_budget = RowGroup("global_budget", cursor, cursor + 1)
        cursor = global_budget.stop
    nonnegative = RowGroup(
        "nonnegative", cursor, cursor + n_nonnegative
    )
    cursor = nonnegative.stop
    if cursor != int(prob["m"]):
        raise ValueError(
            f"row groups cover {cursor} rows but problem has {prob['m']}"
        )
    return Full5RowGroups(
        constraints_1=constraints_1,
        constraints_2=constraints_2,
        constraints_3=constraints_3,
        s_equalties=s_equalties,
        q_equalties=q_equalties,
        path_l1=path_l1,
        pair_l1=pair_l1,
        downside=downside,
        global_budget=global_budget,
        nonnegative=nonnegative,
    )


def full5_row_groups_dict(prob) -> dict[str, object]:
    """Return a JSON-serializable row-group description."""
    groups = full5_row_groups(prob)
    result: dict[str, object] = {}
    for name, value in groups.as_dict().items():
        if value is None:
            result[name] = None
        else:
            result[name] = {
                "start": int(value["start"]),
                "stop": int(value["stop"]),
                "count": int(value["stop"] - value["start"]),
            }
    return result
