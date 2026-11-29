# Mathematics used by the RAG system

This project uses mathematics in three places. Dense retrieval compares vector directions, BM25 scores matching terms, and Reciprocal Rank Fusion combines two ranked lists. The evaluator then measures whether the required evidence and grounded answers were found.

## Cosine similarity

For two nonzero vectors \(A\) and \(B\),

\[
\cos(A,B)=\frac{A\cdot B}{\lVert A\rVert\lVert B\rVert}.
\]

In summation notation for vectors with \(n\) coordinates,

\[
\cos(A,B)=
\frac{\sum_{i=1}^{n} A_iB_i}
{\sqrt{\sum_{i=1}^{n}A_i^2}\sqrt{\sum_{i=1}^{n}B_i^2}}.
\]

For \(A=[1,2]\) and \(B=[2,1]\):

\[
A\cdot B=(1)(2)+(2)(1)=4,
\]

\[
\lVert A\rVert=\sqrt{1^2+2^2}=\sqrt5,\qquad
\lVert B\rVert=\sqrt{2^2+1^2}=\sqrt5,
\]

\[
\cos(A,B)=\frac{4}{\sqrt5\sqrt5}=\frac45=0.8.
\]

The embedding code divides every vector by its L2 norm before searching. If
\(\hat A=A/\lVert A\rVert\) and \(\hat B=B/\lVert B\rVert\), then

\[
\hat A\cdot\hat B
=\left(\frac{A}{\lVert A\rVert}\right)\cdot
 \left(\frac{B}{\lVert B\rVert}\right)
=\frac{A\cdot B}{\lVert A\rVert\lVert B\rVert}
=\cos(A,B).
\]

That is why [the dense retriever](../src/embedding_retriever.py) can calculate cosine similarity with the NumPy expression `self.vectors @ query_vector`.

Cosine similarity can confuse related wording with relevant evidence. “Python lists are mutable” and “Python lists are not mutable” share almost every word while making opposite claims. The pinned `all-MiniLM-L6-v2` model produced an observed cosine similarity of **0.937858** for those two sentences. It produced **0.543750** between “Python lists are mutable” and “Python tuples are immutable.” These values were measured locally with model revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`; they are observations from this model and revision, not universal constants. A high similarity means nearby vector directions. It does not establish factual agreement or relevance to every detail of a question. [Measured values](../results/cosine_examples.json)

The formula and hand calculation above are concise enough to copy into the final four-page report.

## BM25 keyword scoring

BM25 rewards query terms that occur in a chunk, especially terms that are rare across the index. For query \(q\) and chunk \(d\), the implementation in `rank_bm25.BM25Okapi` uses this form:

\[
\operatorname{BM25}(q,d)=
\sum_{t\in q}
\operatorname{IDF}(t)\cdot
\frac{f(t,d)(k_1+1)}
{f(t,d)+k_1\left(1-b+b\frac{|d|}{\operatorname{avgdl}}\right)}.
\]

Here \(f(t,d)\) is the term frequency in the chunk, \(|d|\) is the chunk length in indexed tokens, and \(\operatorname{avgdl}\) is the mean indexed length. The project uses the library defaults \(k_1=1.5\) and \(b=0.75\).

- Higher term frequency raises the score, with diminishing returns.
- Higher inverse document frequency gives rare terms more weight.
- \(k_1\) controls how quickly repeated occurrences saturate.
- \(b\) controls document-length normalization. A value of 0 disables it, while 1 applies the full length adjustment.

For a term appearing in \(n(t)\) of \(N\) chunks, `BM25Okapi` first computes

\[
\operatorname{IDF}(t)=\log\left(\frac{N-n(t)+0.5}{n(t)+0.5}\right).
\]

The library replaces negative IDFs with \(\epsilon\) times the average IDF, using the project’s default \(\epsilon=0.25\). The retriever returns only positive total scores. This detail matters because BM25 variants use different IDF conventions.

## Reciprocal Rank Fusion

BM25 scores and cosine similarities have different units and ranges. The project combines their ranks with Reciprocal Rank Fusion:

\[
\operatorname{RRF}(d)=\sum_{r\in\{\text{BM25,dense}\}}
\frac{1}{c+\operatorname{rank}_r(d)}.
\]

Ranks start at 1, \(c=60\), and a chunk missing from one candidate list contributes zero. Suppose BM25 ranks \(A\) first and \(B\) second, while dense retrieval ranks \(B\) first and \(A\) third:

\[
\operatorname{RRF}(A)=\frac1{61}+\frac1{63}\approx0.032266,
\]

\[
\operatorname{RRF}(B)=\frac1{62}+\frac1{61}\approx0.032522.
\]

Chunk \(B\) wins because it ranks near the top in both lists. These scores express rank agreement. They are not probabilities of relevance.

## Recall@K and MRR

The evaluator uses stable evidence groups. A group represents one required answer point. Several overlapping chunks may be alternative valid matches for the same passage, so retrieving any complete alternative satisfies the group. If a passage was split across chunks, all chunks in its recorded joint cover are required.

This differs from ordinary chunk-level recall, which divides the number of retrieved relevant chunk IDs by all relevant chunk IDs. Chunk-level recall can penalize a system for missing redundant overlapping windows even after it retrieved the underlying passage. Evidence-group recall measures whether the information needed to answer was recovered.

For question \(j\),

\[
\operatorname{Recall@K}_j=
\frac{\text{required evidence groups completed in the top }K}
{\text{all required evidence groups}}.
\]

The reported recall is the macro average across answerable questions. Suppose a two-part question has groups \(g_1\) and \(g_2\). At \(K=3\), the ranking completes only \(g_1\), so Recall@3 is \(1/2=0.5\). If both groups are complete by rank 5, Recall@5 is 1. Complete evidence retrieval is 1 only in the latter case. Unanswerable questions have no relevant evidence and are excluded.

MRR uses the first relevant result:

\[
\operatorname{RR}_j=
\begin{cases}
1/r_j,&\text{if the first relevant chunk occurs at rank }r_j,\
0,&\text{if none occurs in the evaluated ranking,}
\end{cases}
\qquad
\operatorname{MRR}=\frac1Q\sum_{j=1}^{Q}\operatorname{RR}_j.
\]

For three questions whose first relevant ranks are 1, 3 and missing, the reciprocal ranks are \(1\), \(1/3\) and \(0\). Thus

\[
\operatorname{MRR}=\frac{1+1/3+0}{3}=\frac49\approx0.444.
\]

MRR rewards an early first hit. It does not show whether every evidence group for a multi-part question was retrieved. In this project, BM25 and dense MRR use their full returned rankings. Hybrid MRR ends at the RRF candidate union. The evaluator also records MRR@K for a common cutoff.

## Generation metrics

The definitions below match [the final evaluator](../evaluation/final_report.py):

- **Claim-level faithfulness** is the number of atomic factual assertions labeled supported by their actual cited text divided by all reviewed factual assertions. Unsupported and contradicted assertions remain in the denominator.
- **Fully faithful answer rate** is the number of substantive returned answers whose every reviewed assertion is supported divided by all substantive returned answers. Abstentions and invalid responses do not enter this denominator.
- **Citation validity rate** is the number of citation-ID occurrences that identify a retrieved chunk divided by all citation-ID occurrences in delivered answers. A valid ID does not prove that the text supports the claim.
- **Abstention accuracy** is the number of questions labeled unanswerable whose final status is `abstained`, divided by all labeled unanswerable questions.
- **False abstention rate** is the number of answerable questions whose final status is `abstained`, divided by all answerable questions.
- **Answer coverage** is the number of substantive delivered answers divided by all questions.

Provider errors, execution errors and invalid responses stay in the abstention and end-to-end denominators. They do not receive credit as correct abstentions. Correctness is reviewed separately from faithfulness because a claim can be well cited yet omit an essential part of the question.

## Interview revision

**Why use cosine similarity?** It compares vector direction rather than magnitude, so it asks whether two embeddings emphasize similar learned features.

**Why normalize embeddings?** Unit vectors have norm 1, which makes their dot product exactly the cosine similarity and allows fast matrix multiplication.

**Can a high cosine score prove relevance?** No. Similar wording, shared subject matter and even opposite statements can produce nearby vectors.

**Why is BM25 useful beside embeddings?** It strongly rewards exact, rare identifiers such as `ZipFile.testzip`, which semantic embeddings can blur with related APIs.

**Why not add BM25 and cosine scores directly?** Their scales have different meanings. RRF uses positions in each ranking and avoids choosing an arbitrary numeric conversion.

**What does Recall@K answer?** It asks what fraction of the evidence required for an answer appears in the first \(K\) chunks.

**What does MRR miss?** It sees only the first relevant result. A two-document question can have excellent MRR while still missing its second source.

**What is the difference between faithfulness and correctness?** Faithfulness asks whether citations support the generated claims. Correctness asks whether the displayed answer fully and accurately answers the question.

**Why are errors kept in abstention denominators?** An API or validation failure is not a successful refusal. Keeping it in the denominator prevents reliability failures from inflating accuracy.
