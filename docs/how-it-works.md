# How Distill works

These notes explain each part and the reason behind it.

## 1. What is recorded

A run is a task, the tool calls an agent made for it, and what came back. Tools are marked as reads or writes. A read can be repeated at any time. A write changes something.

Two runs are the same if they made the same writes. The order of writes, extra look-ups and the wording of free-text notes do not count, and `12` equals `12.0`.

## 2. Finding the program

`compiler.py` works from the effects backwards.

1. **Reads.** For each read tool it asks where the arguments came from. `get_order(order_id=...)` got its id from the task, so `order` becomes a fact that later rules can use. A read made once per list item becomes a fact about the item.
2. **Values.** For each argument of each write, `learn.py` lists the rules that give the right value in every run: a copied field, a sum, a product, a cap, a date shift, a small table, the best item of a list, or a piece of text.
3. **Decisions.** Writes that never happen in the same run are alternatives. Distill puts them in the order that makes each test simplest, which is how people write policies too: first the late refunds, then the large ones, then the rest.
4. **Loops.** If a tool is called several times, Distill looks for the list whose items match the calls, and for the test that separates chosen items from the others.

Text rules (`text.py`) follow FlashFill: a rule joins fixed text and pieces cut from the input. A best-first search over "how much of every example has been written" gives the cheapest rules first.

No language model is involved in this step.

## 3. The price of a rule

Many rules fit the same runs. Each has a price in bits, which says how surprising it would be before seeing any run. A copied field costs about 3 bits. The limit 5000 costs less than 4937. A text rule pays for every fixed letter.

The price does three things:

- The cheapest rule becomes the code.
- Every rule keeps a weight of 2 to the power of minus its price, for the next section.
- A run that no cheap rule explains costs 12 bits to set aside. If that is cheaper than a rule that explains it, the run is reported as odd. That is how mistakes of the agent are found. Before a run is dropped for good, Distill checks whether a slightly longer rule can explain it, because a rare case looks like a mistake at first.

## 4. Knowing when it is not sure

`hole.py` keeps up to a few hundred fitting rules for every value and every decision. For a new task it asks all of them. If rules with more than 5% of the weight disagree with the best one, the task goes to the agent.

The past runs approved 4,028 and escalated 5,317. The code says 5,000, but 4,500 and 5,250 fit as well. An order of 5,100 is therefore handed over, and an order of 300 is not. The answer of the agent then removes the rules that were wrong.

This is the idea of version spaces (Mitchell) and of learners that know what they know (Li, Littman and Walsh). It comes with a clear condition: if the real rule is among the kept ones, and all kept ones agree, the answer is right. If the real rule is not among them, nothing is promised. Section 5 is there for that case.

Two cases are always handed over: a label that was never seen, such as a new department, and data with an unknown shape.

## 5. The shadow test

New code does not act. The agent does the task, and the plan of the code is compared with what the agent did. If they differ, a person says who was right.

`stats.py` treats every comparison as a bet against the claim "this code is wrong at least 5% of the time". When the money has grown 20 times, the claim is rejected with 95% confidence and the code goes live. The bet can be read after every task without cheating (Ville's inequality). A clean record needs about 65 comparisons.

Only tasks that the code would have done itself are counted. When code improves in the shadow or in use, the count goes on, because it mostly changes where it used to ask. That is a practical choice: the 95% is strictly true for the sequence of versions that was tested, not for one frozen version.

## 6. Live, and noticing change

The whole plan is worked out before the first write. If anything is unclear, the agent starts from a clean state. It never inherits half-finished work.

The agent still does 10% of live tasks, picked at random, and the code is compared with it. A second bet looks for the opposite claim, "the code is wrong more than 5% of the time", with a 1% chance of ever ringing falsely. One confirmed mistake sends the code back into the shadow until 20 comparisons in a row are clean.

When the alarm rings, runs from before the first miss are dropped and the job is learned again. The page can show the two versions side by side, so a person sees that 30 days became 14.

## 7. What it cannot do

- It learns what the agent does, not what it should do. If the agent always makes the same mistake, the code makes it too.
- It needs work that follows rules on structured data. Reading the mood of a message stays with the agent.
- The rules must be in its vocabulary. There is no recursion, no matching of two lists, and no more than two or three conditions in one test.
- A rare exception that never came up cannot be known. The random checks find it only by luck.
- A change that affects few tasks is noticed late. See the results.
- Reads must not change anything, and must give the same answer when repeated within one task.
