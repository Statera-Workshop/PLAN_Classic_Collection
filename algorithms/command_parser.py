"""Rule-based command understanding with a short dialogue: the simple comparison for language models."""
import re

import numpy as np

from classic_kit import outcome

INFO = dict(
    type="rule_based_comparator", family="command understanding",
    name="Rule-based command parser", paper="Bobrow et al., GUS, a frame-driven dialog system, Artificial Intelligence 1977",
    function="semantics.text_language", nodes=["E18", "F06"], inputs="command text in English or Korean", outputs="intent, slots, question for a missing slot",
    origin="new", limits="understands only the listed words; the test sentences come from the same authors: test it with recorded commands of real users")

PLACES = {"dock": ["dock", "charger", "charging station", "충전소", "충전 스테이션"], "warehouse": ["warehouse", "storage", "창고"],
          "line a": ["line a", "a line", "a라인", "a 라인"], "line b": ["line b", "b line", "b라인", "b 라인"], "office": ["office", "사무실"]}
ITEMS = {"box": ["box", "boxes", "carton", "박스", "상자"], "pallet": ["pallet", "팔레트", "파렛트"], "part": ["part", "parts", "부품"]}
# order matters: stop first, because a wrong stop is cheaper than a missed one
INTENTS = [("stop", r"\b(stop|halt|freeze)\b|멈춰|멈추|정지|스톱"), ("cancel", r"\b(cancel|abort|forget it)\b|취소|그만"),
           ("status", r"\b(status|battery|where are you|how much)\b|상태|배터리|어디야|어디 있"),
           ("bring", r"\b(bring|deliver|carry|take|fetch|transport)\b|가져|옮겨|운반|배달|갖다"),
           ("go", r"\b(go|move|drive|come|return|head)\b|이동|가줘|가 줘|돌아가|돌아와|와줘|으로 가|로 가")]
SLOTS = dict(go=["place"], bring=["item", "place"])
NEGATION = r"\b(don't|do not|never)\b|하지 ?마|지 ?마|말고"


def find(text, table):
    """Name of the last listed word in the text, so that 'from the warehouse to line A' gives line A."""
    hits = [(text.rfind(w), len(w), k) for k, words in table.items() for w in words if w in text]
    return max(hits)[2] if hits else None


def parse(text):
    t = " " + re.sub(r"\s+", " ", text.lower().strip()) + " "
    intent = next((k for k, p in INTENTS if re.search(p, t)), None)
    if intent in ("go", "bring") and re.search(NEGATION, t):
        intent = "cancel"
    out = dict(intent=intent)
    if intent in SLOTS:
        target = re.search(r"\bto (?:the )?([a-z ]+?)(?= from |[.,!?]| $)", t)
        place = (find(target[1], PLACES) if target else None) or find(re.sub(r"from (the )?\w+( [ab]\b)?|\S+에서", "", t), PLACES)
        out.update({s: place if s == "place" else find(t, ITEMS) for s in SLOTS[intent]})
    return out


class Dialogue:
    """Asks for one missing slot at a time and keeps the open command."""
    ASK = dict(place="Where to?", item="Which item?")

    def __init__(self):
        self.open = None

    def hear(self, text):
        new = parse(text)
        if self.open and new["intent"] in (None, self.open["intent"]):
            table = dict(place=PLACES, item=ITEMS)
            for s, v in self.open.items():
                if v is None:
                    self.open[s] = find(text.lower(), table[s])
        else:
            self.open = new if new["intent"] else None
        if not self.open:
            return None, "Please say it in another way."
        gap = next((s for s, v in self.open.items() if v is None), None)
        if gap:
            return None, self.ASK[gap]
        done, self.open = self.open, None
        return done, "OK"


def keyword(text):
    """Reference: first matching keyword of each kind."""
    t, words = text.lower(), dict(go=["go", "이동", "가줘"], bring=["bring", "가져"], stop=["stop", "정지"], cancel=["cancel", "취소"], status=["status", "상태"])
    i = next((k for k, w in words.items() if any(x in t for x in w)), None)
    first = lambda table: next((k for k, w in table.items() if w[0] in t or w[-1] in t), None)
    return dict(intent=i, **({s: first(PLACES if s == "place" else ITEMS) for s in SLOTS.get(i, [])}))


TESTS = [("go", "please drive to the {p}"), ("go", "could you head over to {p} now?"), ("go", "return to the {p}."), ("go", "{pk}로 이동해 줘"), ("go", "지금 {pk}로 가줘"),
         ("bring", "bring a {i} to the {p}"), ("bring", "take the {i} from the office to {p}"), ("bring", "can you deliver one {i} to {p}, please"),
         ("bring", "{pk}로 {ik} 하나 가져다줘"), ("bring", "사무실에서 {pk}로 {ik} 옮겨 줘"), ("bring", "we need the {i} at {p}"),
         ("stop", "stop right now"), ("stop", "Halt!"), ("stop", "당장 멈춰"), ("stop", "whoa, hold on"), ("cancel", "cancel the last order"),
         ("cancel", "do not go to the {p}"), ("cancel", "방금 거 취소해"), ("cancel", "never mind"), ("status", "how much battery is left?"),
         ("status", "지금 어디야?"), ("status", "what are you doing?"), (None, "what is the weather today"), (None, "점심 뭐 먹지"), (None, "let us go over the budget")]


def check(seed, n=500):
    rng, a, b, stops = np.random.default_rng(seed), 0, 0, []
    for _ in range(n):
        intent, text = TESTS[rng.integers(len(TESTS))]
        p, i = (list(x)[rng.integers(len(x))] for x in ({k: v for k, v in PLACES.items() if k != "office"}, ITEMS))
        say = lambda words, korean: rng.choice([w for w in words if (max(w) > "~") == korean])
        text = text.format(p=say(PLACES[p], False), i=say(ITEMS[i], False), pk=say(PLACES[p], True), ik=say(ITEMS[i], True))
        truth = dict(intent=intent, **{s: p if s == "place" else i for s in SLOTS.get(intent, [])})
        a, b = a + (parse(text) == truth), b + (keyword(text) == truth)
        if intent == "stop":
            stops.append(parse(text)["intent"] == "stop")
    return outcome("commands with correct intent and slots", a / n, b / n, "higher",
                   notes=f"{n} sentences from {len(TESTS)} templates in English and Korean, some outside the rules, {100 * np.mean(stops):.0f} % of the stop "
                         "commands found; reference: keyword matching")
