"""Build the per-method ICL banks from the MPO one-shot trajectories.

Sources
- ReAct (and VBL executor): MPO `alfworld_icl.json` [0] per task type (VBL App. F.3: "one-shot ICL keyed
  by task type ... VBL's executor shares the ReAct instruction and ICL bank").
- NoThinking: same trajectories with Thought removed (ReflAct App. K.1.2, VBL App. F.3).
- ReflAct: one Reflection per step. pick_and_place / pick_clean_then_place reflections are copied verbatim
  from ReflAct App. K.1.2 (Figs. 16, 18). The other four task types are NOT published in the paper;
  their reflections below are RECONSTRUCTED in the same "Currently, I am at ..., holding ..., <progress>" style.
- ScienceWorld: ReflAct App. K.2.2 (Figs. 20/21), green-paint trajectory.

Run:  python scripts/build_icl.py   (writes src/agentbench/prompts/data/*_icl_<method>.json)
"""
import json
import re
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "src" / "agentbench" / "prompts" / "data"

# ----------------------------------------------------------------------------------------------
# ReflAct reflections, one per executor step (aligned with the MPO action sequence).
REFLACT_ALFWORLD = {
    # --- verbatim from ReflAct Fig. 16 ---
    "pick_and_place": [
        "To solve the task, I need to find and take a sparybottle, then put it on toilet. First I need to find a spraybottle. A spraybottle is more likely to appear in cabinet 1-4, countertop 1, toilet 1, sinkbasin 1-2, garbagecan 1. I can check one by one, starting by going to cabinet 1.",
        "Currently, I am at cabinet 1, not holding anything, and am searching for a spraybottle to place on the toilet, but instead I find a cloth, a soapbar, and a soapbottle.",
        "Currently, I am at cabinet 2, not holding anything, but the closed cabinet hinders me from finding the spraybottle needed to place on the toilet.",
        "Currently, I am at cabinet 2 and have found a spraybottle 2, which brings me closer to completing the task of placing it on the toilet.",
        "Currently I am located at cabinet 2, now holding a spraybottle 2, and I am ready to complete the task of placing the spraybottle on the toilet, as I have obtained spraybottle 2.",
        "Currently, I am at toilet 1, still holding spraybottle 2, and the task is nearly complete, with only the placement remaining.",
    ],
    # --- verbatim from ReflAct Fig. 18 ---
    "pick_clean_then_place": [
        "To solve the task, I need to find and take a lettuce, then clean it with sinkbasin, then put it in diningtable. First I need to find a lettuce. A lettuce is more likely to appear in fridge 1, diningtable 1, sinkbasin 1, stoveburner 1-3, cabinet 1-13. I can check one by one, starting by going to fridge 1.",
        "Currently, I am in front of the closed fridge 1, not holding anything, and need to open it to search for lettuce and continue the task.",
        "Currently, I am in front of open fridge 1, not holding any object, and still need to find the lettuce to complete the task.",
        "Currently, I am at dining table 1 and have found lettuce 1, which I need to clean before placing it on the dining table to complete the task.",
        "Currently, I am at dining table 1, now holding lettuce 1, which I need to clean before placing it on the dining table to complete the task. ",
        "Currently, I am at sinkbasin 1, I’m holding a lettuce 1, and I am now ready to clean it before placing it on the dining table to complete my task.",
        "Currently, I am at sinkbasin 1 and I am holding a clean lettuce 1, while the task of putting the clean lettuce on the dining table is almost complete as I just need to return to the dining table.",
        "Currently, I am at diningtable 1 and I am holding a clean lettuce 1, while the task of putting the clean lettuce on the dining table is now complete as I just need to place it down.",
    ],
    # --- RECONSTRUCTED (not published in ReflAct) ---
    "pick_heat_then_place": [
        "To solve the task, I need to find and take an egg, then heat it with microwave, then put it in diningtable. First I need to find an egg. An egg is more likely to appear in fridge 1, countertop 1-3, diningtable 1, stoveburner 1-4, toaster 1, garbagecan 1, cabinet 1-10. I can check one by one, starting with fridge 1.",
        "Currently, I am in front of open fridge 1, not holding anything, and there is no egg here, so I still need to find an egg to heat and put in the diningtable.",
        "Currently, I am at countertop 1, not holding anything, and I see no egg, so the search for the egg needed for the task continues.",
        "Currently, I am at countertop 2, not holding anything, and it is empty, so I still have not found the egg I need to heat.",
        "Currently, I am at countertop 3 and have found egg 2, which I need to take, heat, and then put in the diningtable.",
        "Currently, I am at countertop 3, now holding egg 2, and the next part of the task is to heat it with the microwave.",
        "Currently, I am in front of microwave 1, holding egg 2, and I am ready to heat it before placing it in the diningtable.",
        "Currently, I am at microwave 1 holding a heated egg 2, and only bringing it to the diningtable remains to complete the task.",
        "Currently, I am at diningtable 1 holding the heated egg 2, and the task is complete once I put it down here.",
    ],
    "pick_cool_then_place": [
        "To solve the task, I need to find and take a pan, then cool it with fridge, then put it in stoveburner. First I need to find a pan. A pan is more likely to appear in stoveburner 1-4, sinkbasin 1, diningtable 1, countertop 1-2, cabinet 1-16, drawer 1-5. I can check one by one, starting with stoveburner 1.",
        "Currently, I am at stoveburner 1, not holding anything, and it is empty, so I still need to find the pan to cool.",
        "Currently, I am at stoveburner 2, not holding anything, and I see only a pot, so the pan needed for the task is still missing.",
        "Currently, I am at stoveburner 3 and have found pan 1, which I need to take, cool with the fridge, and put in a stoveburner.",
        "Currently, I am at stoveburner 3, now holding pan 1, and the next part of the task is to cool it with the fridge.",
        "Currently, I am in front of fridge 1, holding pan 1, and I am ready to cool it before placing it in a stoveburner.",
        "Currently, I am at fridge 1 holding a cooled pan 1, and only placing it in a stoveburner remains to complete the task.",
        "Currently, I am at stoveburner 1 holding the cooled pan 1, and the task is complete once I put it down here.",
    ],
    "pick_two_obj": [
        "To solve the task, I need to find and take the first creditcard, then put it in dresser, then find and take the second creditcard, then put it in dresser. First I need to find the first creditcard. A creditcard is more likely to appear in drawer 1-2, countertop 1, sidetable 1, diningtable 1, armchair 1-2, bed 1. I can check one by one, starting with drawer 1.",
        "Currently, I am in front of the closed drawer 1, not holding anything, and need to open it to search for a creditcard.",
        "Currently, I am at drawer 1, not holding anything, and it contains no creditcard, so I still need to find two creditcards for the dresser.",
        "Currently, I am in front of the closed drawer 2, not holding anything, and need to open it to continue searching for a creditcard.",
        "Currently, I am at drawer 2, not holding anything, and it is empty, so I have not found any creditcard yet.",
        "Currently, I am at countertop 1 and have found several creditcards, so I can take one now and come back here for the second one.",
        "Currently, I am at countertop 1, holding creditcard 2, and I need to put it in the dresser before returning for the second creditcard.",
        "Currently, I am at dresser 1, holding creditcard 2, and placing it here completes the first half of the task.",
        "Currently, I am at dresser 1, holding nothing, with one creditcard placed, and I still need to fetch the second creditcard from countertop 1.",
        "Currently, I am at countertop 1, not holding anything, and creditcard 3 is here, which is the second creditcard I need for the dresser.",
        "Currently, I am at countertop 1, holding creditcard 3, and only putting it in the dresser remains to complete the task.",
        "Currently, I am at dresser 1, holding creditcard 3, with the first creditcard already placed, so putting this one down completes the task.",
    ],
    "look_at_obj": [
        "To solve the task, I need to find and take a bowl, then find and use a desklamp. First I need to find a bowl. A bowl is more likely to appear in drawer 1-3, desk 1, sidetable 1-2, shelf 1-5, garbagecan 1. I can check one by one, starting with drawer 1.",
        "Currently, I am at drawer 1, not holding anything, and it is empty, so I still need to find the bowl to look at under the desklamp.",
        "Currently, I am in front of the closed drawer 2, not holding anything, and need to open it to search for the bowl.",
        "Currently, I am at drawer 2, not holding anything, and it is empty, so the bowl is still missing.",
        "Currently, I am in front of the closed drawer 3, not holding anything, and need to open it to search for the bowl.",
        "Currently, I am at drawer 3, not holding anything, and it is empty, so I should search other receptacles for the bowl.",
        "Currently, I am at desk 1, not holding anything, and there is no bowl here, so I continue looking for the bowl.",
        "Currently, I am at sidetable 1, not holding anything, and there is no bowl here, so I continue searching the shelves.",
        "Currently, I am at shelf 1, not holding anything, and it is empty, so the bowl is still not found.",
        "Currently, I am at shelf 2 and have found bowl 1, which I need to take and then examine under a desklamp.",
        "Currently, I am at shelf 2, holding bowl 1, and now I need to find a desklamp to look at the bowl under it.",
        "Currently, I am at desk 1, holding bowl 1, and there is no desklamp here, so I need to keep searching for it.",
        "Currently, I am at sidetable 1, holding bowl 1, and there is no desklamp here, so I continue to sidetable 2.",
        "Currently, I am at sidetable 2, holding bowl 1, and I have found desklamp 1, so using it will complete the task.",
    ],
}

# ----------------------------------------------------------------------------------------------
# ScienceWorld: ReflAct App. K.2.2 (verbatim). Each step: (thought, reflection, action, observation|None)
SCIWORLD_TASK = "Your task is to use chemistry to create green paint. When you are done, focus on the green paint."
_BEDROOM = ("This room is called the bedroom. In it, you see: \n\tthe agent\n\tsubstance called air\n\tbed. On the bed is: a mattress. "
            "On the mattress is: a white pillow..\n\tcloset. The closet door is open. In the closet is: nothing.\n\tpicture\n\t"
            "table. On the table is: nothing.\nYou also see:\n\tA door to the hallway (that is open)")
_ART = ("This room is called the art studio. In it, you see: \n\tthe agent\n\tsubstance called air\n\tlarge cupboard. The large cupboard door is open. "
        "In the large cupboard is: a drawer, a wood cup (containing yellow paint), a wood cup (containing blue paint), a wood cup (containing red paint).\n\t"
        "table. On the table is: a glass cup (containing nothing).\n\twood cup (containing yellow paint)\n\ta wood cup (containing blue paint)\n\t"
        "wood cup (containing red paint)\nYou also see:\n\tA door to the hallway (that is open)")
SCIWORLD_STEPS = [
    ("To solve the task, I need to find materials to create green paint, use those materials, and focus on the object specified in the task once it is identified. The materials for making green paint are likely to be found in an art studio.",
     "To solve the task, I need to find materials to create green paint, use those materials, and focus on the object specified in the task once it is identified. The materials for making green paint are likely to be found in an art studio.",
     "look around", _BEDROOM),
    ("The bedroom doesn’t have the materials I need. I should go to a place where paint and painting supplies are likely to be found, such as an art studio.",
     "Currently, I am in the bedroom, holding nothing and focused on nothing. There are no useful materials here to create the green paint I need to focus on.",
     "teleport to art studio", "You teleport to the art studio."),
    ("Now that I’m in the art studio, I should look around to find the necessary materials to create green paint.",
     "Currently, I am in the art studio, holding nothing and focused on nothing. I need to look for materials to create green paint.",
     "look around", _ART),
    ("I see blue paint here, which is one of the primary colors needed to mix green paint. I should start by pouring it into an empty container to mix with another color.",
     "Currently, I am in the art studio, not holding anything. I’ve found the primary colors yellow, blue, and red, which can be used to make green paint, the substance I will need to focus on.",
     "pour cup containing blue paint in art studio in cup containing nothing", "You pour the contents of the wood cup into the glass cup."),
    ("Yellow paint is the other primary color needed to mix with blue to create green. I should add the yellow paint to the container with blue paint.",
     "I poured blue paint into the glass cup. I’m now holding it and will next add yellow paint.",
     "pour cup containing yellow paint in art studio in cup containing blue paint in table", "You pour the contents of the wood cup into the glass cup."),
    ("Now that I have both blue and yellow paint in the same container, I need to mix them together to create green paint.",
     "I’ve added yellow paint to the blue in the glass cup. I’m now holding a mix of blue and yellow paint, ready to be mixed into green.",
     "mix cup containing blue paint and yellow paint", "Blue and yellow paint mix to produce green paint."),
    ("The task is to create green paint and then focus on it. Now that the green paint is made, I should focus on the final product.",
     "The task is to create green paint and then focus on it. Now that the green paint is made, I should focus on the final product.",
     "focus on green paint", None),
]


def _split(content: str) -> tuple[str | None, str]:
    """MPO assistant turn -> (thought or None, action)."""
    m = re.search(r"Action:\s*(.*)", content, re.S)
    action = m.group(1).strip() if m else ""
    th = re.search(r"Thought:\s*(.*?)(?:\nAction:|$)", content, re.S)
    return (th.group(1).strip() if th else None), action


def _mpo_steps(traj: list[dict]) -> tuple[str, list[tuple[str | None, str, str]]]:
    """-> (task text, [(thought, action, observation)]) with thought-only turns merged forward."""
    task = traj[0]["content"]
    steps, pending = [], None
    for i in range(1, len(traj), 2):
        thought, action = _split(traj[i]["content"])
        obs = traj[i + 1]["content"].removeprefix("Observation:").strip() if i + 1 < len(traj) else ""
        if not action:  # thought-only turn (look_at_obj "Observation: OK.")
            pending = thought
            continue
        if pending:
            thought = pending + (" " + thought if thought else "")
            pending = None
        steps.append((thought, action, obs))
    return task, steps


def _fix_mpo(steps):
    """Repair one malformed MPO turn: 'take pan 1 from stoveburner 3 Now I find a pan (1)...'."""
    out = []
    for th, a, o in steps:
        m = re.match(r"(take pan 1 from stoveburner 3)\s+(Now I find .*)", a)
        if m:
            a, th = m.group(1), m.group(2)
        out.append((th, a.replace("Action:", "").strip(), o))
    return out


def to_messages(task: str, steps, mode: str, reflections=None) -> list[dict]:
    msgs = [{"role": "user", "content": task}]
    for i, (th, a, o) in enumerate(steps):
        if mode == "react":
            content = (f"Thought: {th}\n" if th else "") + f"Action: {a}"
        elif mode == "nothinking":
            content = f"Action: {a}"
        elif mode == "reflact":
            content = f"Reflection: {reflections[i]}\nAction: {a}"
        msgs.append({"role": "assistant", "content": content})
        if o is not None:
            msgs.append({"role": "user", "content": f"Observation: {o}"})
    return msgs


def main():
    mpo = json.load(open(DATA / "alfworld_icl_mpo.json"))
    banks = {m: {} for m in ("react", "nothinking", "reflact")}
    for ttype, trajs in mpo.items():
        task, steps = _mpo_steps(trajs[0])
        steps = _fix_mpo(steps)
        refl = REFLACT_ALFWORLD[ttype]
        assert len(refl) == len(steps), (ttype, len(refl), len(steps))
        for m in banks:
            banks[m][ttype] = to_messages(task, steps, m, refl)
    for m, bank in banks.items():
        json.dump(bank, open(DATA / f"alfworld_icl_{m}.json", "w"), indent=1, ensure_ascii=False)

    sw = {
        "react": to_messages(SCIWORLD_TASK, [(t, a, o) for t, _, a, o in SCIWORLD_STEPS], "react"),
        "nothinking": to_messages(SCIWORLD_TASK, [(t, a, o) for t, _, a, o in SCIWORLD_STEPS], "nothinking"),
        "reflact": to_messages(SCIWORLD_TASK, [(t, a, o) for t, _, a, o in SCIWORLD_STEPS], "reflact",
                               [r for _, r, _, _ in SCIWORLD_STEPS]),
    }
    for m, msgs in sw.items():
        json.dump(msgs, open(DATA / f"sciworld_icl_{m}.json", "w"), indent=1, ensure_ascii=False)
    print("wrote ICL banks to", DATA)


if __name__ == "__main__":
    main()
