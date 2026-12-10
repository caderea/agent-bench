"""Executor prompts for NoThinking / ReAct (= VBL executor) / ReflAct.

ALFWorld & ScienceWorld instructions: ReflAct App. K.1.1 / K.2.1 (verbatim, method sentence swapped).
ICL: built by scripts/build_icl.py, rendered in MPO's "first" format (instruction + one example + task
in the first user turn, then alternating assistant/observation turns).
AppWorld: VBL App. F.2 turn formats + Venmo one-shot; the shared protocol text is reconstructed
from the description in VBL App. F.2 (API discovery, supervisor credentials, access_token, complete_task).
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

DATA = Path(__file__).parent / "data"
EXEC_METHOD = {"nothinking": "nothinking", "react": "react", "reflact": "reflact", "vbl": "react"}

# ------------------------------------------------------------------------------------------ ALFWorld
_ALF_HEAD = (
    "Interact with a household to solve a task. Imagine you are an intelligent agent in a household "
    "environment and your target is to perform actions to complete the task goal. At the beginning of your "
    "interactions, you will be given the detailed description of the current environment and your goal to "
    "accomplish. \n"
)
_ALF_TURN = {
    "nothinking": 'For each of your turn, you will be given the observation of the last turn. You should directly '
                  'output the action in this turn. Your output must strictly follow this format:"Action: your next action". ',
    "react": 'For each of your turn, you will be given the observation of the last turn. You should first think about '
             'the current condition and plan for your future actions, and then output your action in this turn. Your '
             'output must strictly follow this format:"Thought: your thoughts.\\n Action: your next action". ',
    "reflact": 'For each of your turn, you will be given the observation of the last turn. You should first reflect in '
               'one sentence on the agent’s state in relation to the task goal, and then output the action for this '
               'turn. Your output must strictly follow this format:"Reflection: your reflection.\\n Action: your next action".',
}
_ALF_TAIL = """
The available actions are:
1. go to recep
2. take obj from recep
3. put obj in/on recep
4. open recep
5. close recep
6. use obj
7. clean obj with recep
8. heat obj with recep
9. cool obj with recep
where obj and recep correspond to objects and receptacles.
After your each turn, the environment will give you immediate feedback based on which you plan your next few steps. if the envrionment output "Nothing happened", that means the previous action is invalid and you should try more options.
Reminder:
The action must be chosen from the given available actions. Any actions except provided available actions will be regarded as illegal."""

# ------------------------------------------------------------------------------------------ ScienceWorld
_SW_HEAD = """You are a helpful assistant to do some scientific experiment in an environment.
In the environment, there are several rooms: kitchen, foundry, workshop, bathroom, outside, living room, bedroom, greenhouse, art studio, hallway
You should explore the environment and find the items you need to complete the experiment.
You can teleport to any room in one step.
All containers in the environment have already been opened, you can directly get items from the containers.
For each of your turn, you will be given the observation of the last turn. """
_SW_TURN = {
    "nothinking": 'You should directly output the action in this turn. Your output must strictly follow this format:"Action: your next action". ',
    "react": 'You should first think about the current condition and plan for your future actions, and then output your action '
             'in this turn. Your output must strictly follow this format:"Thought: your thoughts.\\n Action: your next action". '
             'Remember that you can only output one "Action:" in per response.',
    "reflact": 'You should first reflect on the agent’s state, including the location, inventory, and focused object, in '
               'relation to the task goal. Then, output the action for this turn. Your output must strictly follow this '
               'format:"Reflection: your reflection.\\n Action: your next action".',
}
_SW_TAIL = """

The available actions are:
open OBJ: open a container
close OBJ: close a container
activate OBJ: activate a device
deactivate OBJ: deactivate a device
connect OBJ to OBJ: connect electrical components
disconnect OBJ: disconnect electrical components
use OBJ [on OBJ]: use a device/item
look around: describe the current room
examine OBJ: describe an object in detail
look at OBJ: describe a container’s contents
read OBJ: read a note or book
move OBJ to OBJ: move an object to a container
pick up OBJ: move an object to the inventory
pour OBJ into OBJ: pour a liquid into a container
mix OBJ: chemically mix a container
teleport to LOC: teleport to a specific room
focus on OBJ: signal intent on a task object
wait: task no action for 10 steps
wait1: task no action for a step"""

# ------------------------------------------------------------------------------------------ AppWorld
_AW_PROTOCOL = """You are an AI assistant that completes day-to-day tasks for your supervisor by operating apps (e.g. venmo, spotify, phone, gmail, amazon, file_system, simple_note, splitwise, todoist) through their APIs from a Python REPL.

Protocol:
- Each turn, you write code that is executed in a stateful Python REPL; variables persist across turns. Only what you print() is shown back to you as the observation.
- APIs are called as apis.<app_name>.<api_name>(...). Discover them with:
    apis.api_docs.show_app_descriptions()
    apis.api_docs.show_api_descriptions(app_name='<app>')
    apis.api_docs.show_api_doc(app_name='<app>', api_name='<api>')
- Supervisor information: apis.supervisor.show_profile(), apis.supervisor.show_account_passwords(), apis.supervisor.show_addresses(), apis.supervisor.show_payment_cards().
- Most app APIs require an access_token. Obtain it with apis.<app>.login(username=<the supervisor's email or phone number, as that app's docs say>, password=<that app's password>) and pass access_token=... to protected APIs.
- Paginated APIs return one page at a time; loop over page_index until an empty page is returned.
- Write small chunks of code and only one chunk of code in every step. Make sure everything is working correctly before making any irreversible change.
- Do not make up values; read them from APIs. Do not perform actions the task did not ask for.
- When the task is done, call apis.supervisor.complete_task() . If the task asks a question, pass the final answer: apis.supervisor.complete_task(answer=<answer>) . If you cannot complete the task, call apis.supervisor.complete_task(status="fail").
"""
_AW_TURN = {
    "nothinking": "NoThinking output format: write exactly ONE fenced Python code block (no Thought / Reflection).",
    "react": "ReAct output format: first one line \"Thought: <reasoning>\", then exactly ONE fenced Python code block with your code action.",
    "reflact": "ReflAct output format: first one line \"Reflection: <one sentence on your current state relative to the task goal>\", then exactly ONE fenced Python code block with your code action.",
}
_CODE = "```python\n{}\n```"
_AW_STEP1 = "passwords = apis.supervisor.show_account_passwords()\nprint(passwords)\nprint(apis.api_docs.show_api_descriptions(app_name='venmo'))"
_AW_STEP2 = "profile = apis.supervisor.show_profile()\nresult = apis.venmo.login(username=profile[\"email\"], password=passwords[\"venmo\"])\nprint(result)"
_AW_ICL = {
    "nothinking": f"Example task: Pay my roommate $20 on Venmo for last week’s groceries.\n\n{_CODE.format(_AW_STEP1)}\nObservation: {{...passwords...}} {{...venmo API list...}}\n\n{_CODE.format(_AW_STEP2)}",
    "react": (f"Example task: Pay my roommate $20 on Venmo for last week’s groceries.\n\n"
              f"Thought: I need supervisor credentials and Venmo API docs before logging in.\n{_CODE.format(_AW_STEP1)}\n"
              f"Observation: {{...}}\nThought: I have credentials. Next I log into Venmo to obtain an access_token.\n{_CODE.format(_AW_STEP2)}"),
    "reflact": (f"Example task: Pay my roommate $20 on Venmo for last week’s groceries.\n\n"
                f"Reflection: I have not yet authenticated to Venmo or identified the roommate, so I am still at the start of completing the $20 payment.\n{_CODE.format(_AW_STEP1)}\n"
                f"Observation: {{...}}\nReflection: I now have credentials but still no Venmo access_token, which I need before I can send the payment.\n{_CODE.format(_AW_STEP2)}"),
}

_MPO_WRAP = """{instruction}
---
Here is an example.

{example}
---

Now, it's your turn and here is the task.
{task}"""


@lru_cache(maxsize=None)
def _icl(env: str, method: str):
    return json.load(open(DATA / f"{env}_icl_{method}.json"))


def _render_icl(msgs: list[dict]) -> str:
    out = msgs[0]["content"] + "\n"
    for m in msgs[1:]:
        out += (m["content"] + "\n") if m["role"] == "assistant" else (m["content"] + "\n\n")
    return out.rstrip() + "\n"


def instruction(env: str, method: str) -> str:
    m = EXEC_METHOD[method]
    if env == "alfworld":
        return _ALF_HEAD + _ALF_TURN[m] + _ALF_TAIL
    if env == "sciworld":
        return _SW_HEAD + _SW_TURN[m] + _SW_TAIL
    if env == "appworld":
        return _AW_PROTOCOL + "\n" + _AW_TURN[m]
    if env == "mock":
        return {"nothinking": "Output format: \"Action: your next action\".",
                "react": "Output format: \"Thought: your thoughts.\\n Action: your next action\".",
                "reflact": "Output format: \"Reflection: your reflection.\\n Action: your next action\"."}[m]
    raise ValueError(env)


def initial_user_message(env: str, method: str, task_text: str, task_type: str | None = None) -> str:
    m = EXEC_METHOD[method]
    inst = instruction(env, method)
    if env == "alfworld":
        example = _render_icl(_icl("alfworld", m)[task_type])
    elif env == "sciworld":
        example = _render_icl(_icl("sciworld", m))
    elif env == "appworld":
        example = _AW_ICL[m]
    else:
        example = "Your task is to: take coin from box.\nAction: go to box 1\nObservation: You arrive at box 1."
    return _MPO_WRAP.format(instruction=inst, example=example, task=task_text)
