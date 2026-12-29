"""Testing a model on whole tasks: same scenes for every model, results counted, videos kept."""

import json

from zion_agent.training.settings import GRPOConfig
from zion_agent.training.task_eval import FilmedEnvironment, evaluate_tasks


def looks_only(calls_made):
    """Stands in for a model that reads the robot's state, asks for a wrong tool and gives up."""

    def rollout(env, loaded, *, task_id, seed, language, scene_options, **settings):
        assert settings["temperature"] == 0.0
        env.reset(task_id=task_id, seed=seed, language=language, **scene_options)
        calls_made.append((task_id, seed))
        calls = [
            {"id": "a", "name": "get_robot_state", "arguments": {}},
            {"id": "b", "name": "no_such_tool", "arguments": {}},
        ]
        results = env.step(calls, assistant_text="Looking around.")["results"]
        bundle = env.verify()
        return {
            "language": language,
            "segments": [{"completion_text": "Looking around."}],
            "tool_trace": [
                {"name": c["name"], "arguments": {}, "ok": bool(r["ok"]), "error": r.get("error"), "result": r}
                for c, r in zip(calls, results, strict=True)
            ],
            "verification": bundle["verification"],
            "verification_bundle": bundle,
            "reward": 0.1,
            "robot_time_s": bundle["robot_time_s"],
        }

    return rollout


def test_a_model_that_only_looks_fails_every_task_and_is_filmed(tmp_path):
    config, made = GRPOConfig(render_width=96, render_height=72), []
    env = FilmedEnvironment(
        "pick_place", data_dir=tmp_path / "env", render_width=96, render_height=72, allow_test_provider=True
    )
    try:
        summary = evaluate_tasks(
            env, None, config, tmp_path / "a", tasks=["pick_place", "sorting"], film=True, rollout=looks_only(made)
        )
        assert (summary["attempts"], summary["successes"], summary["calls"]) == (4, 0, 8)
        assert summary["calls_ok"] == 0.5
        assert sum(summary["errors"].values()) == 4
        assert summary["tasks"]["sorting"]["attempts"] == 2
        assert len(set(made)) == 4, "every attempt has its own scene"
        assert len(list((tmp_path / "a").glob("*/try_*/attempt_01/attempt.mp4"))) == 4

        again: list = []
        evaluate_tasks(env, None, config, tmp_path / "a", tasks=["pick_place", "sorting"], rollout=looks_only(again))
        assert again == [], "finished attempts are not repeated"
        evaluate_tasks(env, None, config, tmp_path / "b", tasks=["pick_place", "sorting"], rollout=looks_only(again))
        assert again == made, "the next model gets the same scenes"
    finally:
        env.close()
    saved = json.loads((tmp_path / "a/results.json").read_text())
    assert saved["summary"] == summary
