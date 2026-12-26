"""Task registry: which environment, config and observation schema belong to each skill."""

from dataclasses import dataclass

from polypanda.environments import (
    cell_pick,
    cell_place,
    cell_present,
    cell_scheduler,
    cell_unload,
    door,
    grasp,
    insertion,
    place,
    reach,
    standup,
    transport,
)


@dataclass(frozen=True)
class TaskSpec:
    env_cls: type
    config_cls: type
    obs_schema: str


TASKS = {
    "reach": TaskSpec(reach.ReachEnv, reach.ReachConfig, reach.OBS_SCHEMA),
    "grasp": TaskSpec(grasp.GraspEnv, grasp.GraspConfig, grasp.OBS_SCHEMA),
    "grasp_v2": TaskSpec(grasp.GraspV2Env, grasp.GraspConfig, grasp.OBS_SCHEMA_V2),
    "grasp_v3": TaskSpec(grasp.GraspV3Env, grasp.GraspConfig, grasp.OBS_SCHEMA_V3),
    "grasp_v4": TaskSpec(grasp.GraspV4Env, grasp.GraspConfig, grasp.OBS_SCHEMA_V4),
    "transport": TaskSpec(transport.TransportEnv, transport.TransportConfig,
                          transport.OBS_SCHEMA),
    "transport_residual": TaskSpec(transport.TransportResidualEnv, transport.TransportConfig,
                                   transport.RESIDUAL_OBS_SCHEMA),
    "place": TaskSpec(place.PlaceEnv, place.PlaceConfig, place.OBS_SCHEMA),
    "standup": TaskSpec(standup.StandUpEnv, standup.StandUpConfig, standup.OBS_SCHEMA),
    "standup_v2": TaskSpec(standup.StandUpV2Env, standup.StandUpConfig, standup.OBS_SCHEMA_V2),
    "standup_v3": TaskSpec(standup.StandUpV3Env, standup.StandUpConfig, standup.OBS_SCHEMA_V3),
    "door": TaskSpec(door.DoorEnv, door.DoorConfig, door.OBS_SCHEMA),
    "door_v2": TaskSpec(door.DoorV2Env, door.DoorConfig, door.OBS_SCHEMA_V2),
    "insertion": TaskSpec(insertion.InsertionEnv, insertion.InsertionConfig,
                          insertion.OBS_SCHEMA),
    # v4.2: the pick for insertion (docs/v4_2_pick_env.md; control/cell_actors.SKILL_TASKS)
    "cell_pick": TaskSpec(cell_pick.CellPickEnv, cell_pick.CellPickConfig, cell_pick.OBS_SCHEMA),
    # v4.2: the place (sort) skill, control/cell_actors.SKILL_TASKS["place"]
    "cell_place": TaskSpec(cell_place.CellPlaceEnv, cell_place.CellPlaceConfig,
                           cell_place.OBS_SCHEMA),
    # v4.2: the unload skill (docs/v4_2_unload_env.md), control/cell_actors.SKILL_TASKS["unload"]
    "cell_unload": TaskSpec(cell_unload.CellUnloadEnv, cell_unload.CellUnloadConfig,
                            cell_unload.OBS_SCHEMA),
    # a DRAFT for the next version: the unload with the grip window's errors as inputs
    "cell_unload_window": TaskSpec(cell_unload.CellUnloadWindowEnv, cell_unload.CellUnloadConfig,
                                   cell_unload.OBS_SCHEMA_WINDOW),
    # v4.2: the presentation to the vision camera (docs/v4_2_present_env.md),
    # control/cell_actors.SKILL_TASKS["present"]
    "cell_present": TaskSpec(cell_present.CellPresentEnv, cell_present.CellPresentConfig,
                             cell_present.OBS_SCHEMA),
    # v4.3: the scheduler over the cell model (docs/v4_3_plan.md), and its raw-observation
    # ablation (decision 5: without the expected visit times)
    "cell_scheduler": TaskSpec(cell_scheduler.CellSchedulerEnv,
                               cell_scheduler.CellSchedulerConfig, cell_scheduler.OBS_SCHEMA),
    "cell_scheduler_raw": TaskSpec(cell_scheduler.CellSchedulerRawEnv,
                                   cell_scheduler.CellSchedulerConfig,
                                   cell_scheduler.OBS_SCHEMA_RAW),
}


def task_spec(name: str) -> TaskSpec:
    try:
        return TASKS[name]
    except KeyError:
        raise ValueError(f"unknown task {name!r}; known: {sorted(TASKS)}") from None
