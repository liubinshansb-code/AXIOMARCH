# AXIOMARCH | Research guide

> Beyond Transformers, Back to Human

Developed independently by **刘斌山**, a first-year student at 百步梯创新学院, South China University of Technology. A personal research project with AI-assisted development. See [authorship](../AUTHORS.md) and [third-party credits](../THIRD_PARTY.md).

Use Python 3.11+ with NumPy. From the repository root, run the following commands in a virtual environment.

~~~sh
python -m pip install -r requirements.txt
python mathai.py discover examples/relations.json
python mathai.py demo
python mathai.py solve --label simp11 --model local
python mathai.py inspect summary
python -m unittest -v
~~~

The example contains every assignment of five binary inputs and two output vectors. Discovery searches for the largest proper subset of active variables with a shared two-class partition. A neural student learns this partition. Expected columns are 0 and 3. A consistent partition explains the observations but need not identify the intended rule.

The proof engine uses a historical set.mm prefix. The demo trains three seeds and replays 16 development cases. Add --full to cover all 260 cases. A verified proof is checked with mmverify. Unknown means the search was inconclusive. An arbitrary tokenized statement can use facts already present in the full prefix.

Experimental Boolean transfer and proof ranking are separate. The reported transfer results assume complete truth tables. The set of development proofs has been reused for tuning. Neither benchmark establishes general mathematical reasoning ability.

Original material is source-visible with all rights reserved. No open-source license is granted.
