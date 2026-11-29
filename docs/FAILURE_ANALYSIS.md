# Failure analysis

This analysis uses the saved frozen evaluation outputs. It does not change the final questions, retriever, prompt, model settings or reported metrics. Ground truth and faithfulness annotations were AI-assisted and human-verified by the project author on 2026-11-30.

## Selection method

All 50 final records were inspected. Genuine failures were ordered by: (1) delivered answers containing contradicted claims, (2) delivered answers containing unsupported claims, with more unsupported assertions first, (3) other incorrect delivered answers, (4) false abstentions, (5) invalid responses on unanswerable questions, and (6) other execution or validation failures. Ties use question ID. This selects substantive, reviewable answer failures before lower-information validation failures.

No unanswerable question received an accepted factual answer: three were correctly abstained and seven ended as invalid responses. Therefore there was no observed case in which the model answered an unanswerable question to investigate among the five delivered-answer failures.

## 1. eval-019 · Generation failure

**Question (paraphrased):** A function yielding records saved local state before handing me the first one. Where does execution pick up when I request the next record?

**Expected answer:** The generator resumes where it left off, retaining its data values and execution position.

**Ground-truth support:**
- g1 · [tutorial/classes#generators@169-316](https://docs.python.org/release/3.12.8/tutorial/classes.html#generators): “Each time next() is called on it, the generator resumes where it left off (it remembers all the data values and which statement was last executed).”

**Retrieved context:**
- Rank 1, BM25 36.517352 · [reference/expressions#yield-expressions:160-32:246-403](https://docs.python.org/release/3.12.8/reference/expressions.html#yield-expressions): “generator functions.

When a generator function is called, it returns an iterator known as a generator. That generator then controls the execution of the generator function. The execution starts when one of the generator’s methods is called. At that time, the execution proceeds to the first yield expression, where it is suspended again, returning the value of yield_list to the generator’s caller, or None if yield_list is omitted. By suspended, we mean that all local state is retained, including the current bindings of local variables, the instruction pointer, the internal evaluation stack, and the state of any exception handling. When the execution is resumed by calling one of the generator’s methods, the function can proceed exactly as if the yield expression were just another external call. ”
- Rank 2, BM25 34.574429 · [reference/expressions#asynchronous-generator-functions:160-32:83-218](https://docs.python.org/release/3.12.8/reference/expressions.html#asynchronous-generator-functions): “object is typically used in an async for statement in a coroutine function analogously to how a generator object would be used in a for statement.

Calling one of the asynchronous generator’s methods returns an awaitable object, and the execution starts when this object is awaited on. At that time, the execution proceeds to the first yield expression, where it is suspended again, returning the value of yield_list to the awaiting coroutine. As with a generator, suspension means that all local state is retained, including the current bindings of local variables, the instruction pointer, the internal evaluation stack, and the state of any exception handling. ”
- Rank 3, BM25 33.247245 · [reference/expressions#generator-iterator-methods:160-32:0-158](https://docs.python.org/release/3.12.8/reference/expressions.html#generator-iterator-methods): “This subsection describes the methods of a generator iterator. They can be used to control the execution of a generator function.

Note that calling any of the generator methods below when the generator is already executing raises a ValueError exception.

generator.__next__()

Starts the execution of a generator function or resumes it at the last executed yield expression. When a generator function is resumed with a __next__() method, the current yield expression always evaluates to None. The execution then continues to the next yield expression, where the generator is suspended again, and the value of the yield_list is returned to __next__()’s caller. If the generator exits without yielding another value, a StopIteration exception is raised.

”

**Generated answer:** When you request the next record from a function that yields records, execution picks up where it left off, suspending at the last yield expression and returning its value to the caller. All local state is retained, including current bindings of local variables, instruction pointer, internal evaluation stack, and exception handling state.

**Citations:** ["reference/expressions#generator-iterator-methods:160-32:0-158"]

**Faithfulness annotation:** {"response_sha256": "ef19ca51b2211882cd103c32395f4c3c6b14ad3d65eb64d94a2d0388063ccef0", "reviewer": "AI-assisted Codex review; human-verified by project author on 2026-11-30", "human_review": "verified 2026-11-30", "correct": false, "correctness_reason": "It identifies the resumption point but then says the previous yield suspends and returns its value again, confusing resumption with the next suspension.", "claims": [[{"assertion": "Execution resumes where the generator last yielded.", "label": "supported", "reason": "The __next__ description explicitly resumes at the last executed yield."}, {"assertion": "On resumption it suspends at the previous yield and returns that value.", "label": "contradicted", "reason": "The source says execution continues to the next yield, which supplies the returned value."}, {"assertion": "All local state is retained, including the listed interpreter state.", "label": "unsupported", "reason": "The cited passage describes control flow but does not enumerate the retained locals, instruction pointer, evaluation stack or exception state."}]]}

**Observed cause:** The answer conflated resumption at the last yield with suspending there again and returning its old value. It also cited only rank 3 for interpreter-state details that occur in rank 1. Although the exact labelled tutorial passage was absent, rank 1 states that all local state is retained and rank 3 states that execution resumes at the last yield and continues to the next yield. Together they were sufficient to answer correctly.

**Mixed cause:** The exact labelled passage was not retrieved, but the retrieved reference passages jointly supplied the necessary facts; this is therefore not enough to make retrieval the primary cause.

**Oracle-context diagnostic:** The oracle passage elicited the correct claim about resuming where the generator left off, but the displayed answer was fragmentary and inconsistent with that claim, so schema/claim validation rejected it. Oracle evidence improved the internal claim but did not produce a valid complete response. Status: invalid_response. Answer: None

**Proposed improvement:** Require separate citations for resumption and retained state, and perform claim-to-cited-passage entailment checking before accepting the answer.

## 2. eval-031 · Generation failure

**Question (multi_document):** A CSV report starts with column names. I omit fieldnames in DictReader and count a column’s values with Counter. Does the header contribute a count, and how does most_common() order tied values?

**Expected answer:** The first row supplies field names and is omitted from the data, so it contributes no count. Counter reports tied values in first-encounter order.

**Ground-truth support:**
- g1 · [library/csv#module-contents@4171-4303](https://docs.python.org/release/3.12.8/library/csv.html#csv.DictReader): “If fieldnames is omitted, the values in the first row of file f will be used as the fieldnames and will be omitted from the results.”
- g2 · [library/collections#counter-objects@2597-2839](https://docs.python.org/release/3.12.8/library/collections.html#collections.Counter.most_common): “Return a list of the n most common elements and their counts from the most common to the least. If n is omitted or None, most_common() returns all elements in the counter. Elements with equal counts are ordered in the order first encountered:”

**Retrieved context:**
- Rank 1, BM25 65.710042 · [library/collections#counter-objects:160-32:659-810](https://docs.python.org/release/3.12.8/library/collections.html#counter-objects): “times as its count. Elements are returned in the order first encountered. If an element’s count is less than one, elements() will ignore it.

>>> c = Counter(a=4, b=2, c=0, d=-2)
>>> sorted(c.elements())
['a', 'a', 'a', 'a', 'b', 'b']

most_common([n])

Return a list of the n most common elements and their counts from the most common to the least. If n is omitted or None, most_common() returns all elements in the counter. Elements with equal counts are ordered in the order first encountered:

”
- Rank 2, BM25 51.973685 · [library/csv#module-contents:160-32:2122-2271](https://docs.python.org/release/3.12.8/library/csv.html#module-contents): “class csv.Sniffer

The Sniffer class is used to deduce the format of a CSV file.

The Sniffer class provides two methods:

sniff(sample, delimiters=None)

Analyze the given sample and return a Dialect subclass reflecting the parameters found. If the optional delimiters parameter is given, it is interpreted as a string containing possible valid delimiter characters.

has_header(sample)

Analyze the sample text (presumed to be in CSV format) and return True if the first row appears to be a series of column headers. Inspecting each column, one of two key criteria will be considered to estimate if the sample contains a header:

the second through n-th rows contain numeric values

”
- Rank 3, BM25 51.936308 · [library/csv#module-contents:160-32:1042-1154](https://docs.python.org/release/3.12.8/library/csv.html#module-contents): “Create an object that operates like a regular reader but maps the information in each row to a dict whose keys are given by the optional fieldnames parameter.

The fieldnames parameter is a sequence. If fieldnames is omitted, the values in the first row of file f will be used as the fieldnames and will be omitted from the results. If fieldnames is provided, they will be used and the first row will be included in the results. Regardless of how the fieldnames are determined, the dictionary preserves their original ordering.

”

**Generated answer:** The header contributes to the count because it is considered as a row in the CSV file. Elements with equal counts are ordered in the order first encountered.

**Citations:** ["library/csv#module-contents:160-32:1042-1154", "library/collections#counter-objects:160-32:659-810"]

**Faithfulness annotation:** {"response_sha256": "0805d186d79e18d1cf98dd7670b0ddecad62bf1a750e53aebb8cb1405911d27d", "reviewer": "AI-assisted Codex review; human-verified by project author on 2026-11-30", "human_review": "verified 2026-11-30", "correct": false, "correctness_reason": "Tie ordering is correct but the header rule is reversed for omitted fieldnames.", "claims": [[{"assertion": "The header contributes to the count because it is considered as a row in the CSV file.", "label": "contradicted", "reason": "The cited DictReader rule excludes the header from results when fieldnames are omitted; being the first row does not imply a counted record."}], [{"assertion": "Elements with equal counts are ordered in the order first encountered.", "label": "supported", "reason": "The most_common entry explicitly specifies first-encounter order for ties."}]]}

**Observed cause:** The rank-3 DictReader passage explicitly says the first row supplies field names and is omitted from results, while rank 1 explicitly gives Counter tie order. The answer reversed the first rule despite citing it correctly. All required evidence groups were present in the top-three context.

**Mixed cause:** No retrieval deficit: both required evidence groups appeared in the top-three context. The error is generation-side reasoning over a two-part question.

**Oracle-context diagnostic:** With oracle passages, the answer corrected the header rule, but omitted the Counter part and produced a malformed claim phrased as a question. Validation rejected the response, so oracle context did not yield a valid complete answer. Status: invalid_response. Answer: None

**Proposed improvement:** Add a completeness check that maps each question part to a cited claim, and validate entailment rather than accepting a citation merely because its ID is valid.

## 3. eval-026 · Retrieval failure

**Question (technical_comparison):** For a missing member of a mutable set, how do remove and discard differ?

**Expected answer:** remove raises KeyError; discard leaves the set unchanged.

**Ground-truth support:**
- g1 · [library/stdtypes#set-types-set-frozenset@5253-5353](https://docs.python.org/release/3.12.8/library/stdtypes.html#frozenset.remove): “remove(elem)

Remove element elem from the set. Raises KeyError if elem is not contained in the set.”
- g2 · [library/stdtypes#set-types-set-frozenset@5355-5420](https://docs.python.org/release/3.12.8/library/stdtypes.html#frozenset.discard): “discard(elem)

Remove element elem from the set if it is present.”

**Retrieved context:**
- Rank 1, BM25 28.245052 · [library/heapq#priority-queue-implementation-notes:160-32:0-110](https://docs.python.org/release/3.12.8/library/heapq.html#priority-queue-implementation-notes): “A priority queue is common use for a heap, and it presents several implementation challenges:

Sort stability: how do you get two tasks with equal priorities to be returned in the order they were originally added?

Tuple comparison breaks for (priority, task) pairs if the priorities are equal and the tasks do not have a default comparison order.

If the priority of a task changes, how do you move it to a new position in the heap?

Or if a pending task needs to be deleted, how do you find it and remove it from the queue?

”
- Rank 2, BM25 27.163788 · [library/stdtypes#set-types-set-frozenset:160-32:109-192](https://docs.python.org/release/3.12.8/library/stdtypes.html#set-types-set-frozenset): “, sets do not support indexing, slicing, or other sequence-like behavior.

There are currently two built-in set types, set and frozenset. The set type is mutable — the contents can be changed using methods like add() and remove(). Since it is mutable, it has no hash value and cannot be used as either a dictionary key or as an element of another set. ”
- Rank 3, BM25 27.092559 · [library/stdtypes#set-types-set-frozenset:160-32:1406-1487](https://docs.python.org/release/3.12.8/library/stdtypes.html#set-types-set-frozenset): “, intersection_update(), difference_update(), and symmetric_difference_update() methods will accept any iterable as an argument.

Note, the elem argument to the __contains__(), remove(), and discard() methods may be a set. To support searching for an equivalent frozenset, a temporary one is created from elem.”

**Generated answer:** remove() removes an element from a set and returns True if removed, False if not in the set. discard() removes an element from a set and returns None if removed, None if not in the set.

**Citations:** ["library/stdtypes#set-types-set-frozenset:160-32:109-192", "library/stdtypes#set-types-set-frozenset:160-32:1406-1487"]

**Faithfulness annotation:** {"response_sha256": "bb66dd748a7780ce131df0af7af1a6b7d0e72f4cb49642b7251ba3a4a8da83bf", "reviewer": "AI-assisted Codex review; human-verified by project author on 2026-11-30", "human_review": "verified 2026-11-30", "correct": false, "correctness_reason": "It incorrectly says remove returns False for an absent element and misses the required KeyError.", "claims": [[{"assertion": "remove can remove an element.", "label": "supported", "reason": "The set paragraph identifies remove as a method changing set contents."}, {"assertion": "remove returns True on success.", "label": "unsupported", "reason": "The citation provides no success return contract."}, {"assertion": "remove returns False for an absent member.", "label": "unsupported", "reason": "The citation provides no missing-member contract."}], [{"assertion": "discard removes a present member.", "label": "unsupported", "reason": "The text only describes the admissible argument to discard."}, {"assertion": "discard returns None for both present and absent members.", "label": "unsupported", "reason": "The passage specifies no return value for either case."}]]}

**Observed cause:** The retrieved set chunks mention set operations but do not state the missing-member contracts for remove and discard. The generated answer invented Boolean and None return behavior and omitted the required KeyError distinction. At least one required evidence group was absent from the top-three context.

**Mixed cause:** Primary retrieval failure with a secondary generation failure: the method-contract passage was absent, and the model invented return-value behavior rather than abstaining.

**Oracle-context diagnostic:** The same frozen generator answered correctly when given the labelled passage directly: remove raises KeyError for an absent element, while discard does nothing. This strongly supports retrieval as the primary cause. Status: answered. Answer: remove(elem) raises KeyError if elem is not contained in the set, while discard(elem) does nothing if elem is not present.

**Proposed improvement:** Favor exact API-method sections for contract questions, retrieve a deeper candidate set before reranking, and abstain when the context does not state exception and no-op behavior.

## 4. eval-008 · Generation failure

**Question (direct_factual):** What does the enum.unique decorator do if an enumeration contains an alias?

**Expected answer:** It raises ValueError with details of the alias.

**Ground-truth support:**
- g1 · [library/enum#utilities-and-decorators@1582-1760](https://docs.python.org/release/3.12.8/library/enum.html#enum.unique): “A class decorator specifically for enumerations. It searches an enumeration’s __members__, gathering any aliases it finds; if any are found ValueError is raised with the details:”

**Retrieved context:**
- Rank 1, BM25 42.222117 · [library/enum#utilities-and-decorators:160-32:357-438](https://docs.python.org/release/3.12.8/library/enum.html#utilities-and-decorators): “attributes are defined in the Enum class, and Enum subclasses can define members with the names value and name.

Added in version 3.11.

@enum.unique

A class decorator specifically for enumerations. It searches an enumeration’s __members__, gathering any aliases it finds; if any are found ValueError is raised with the details:

”
- Rank 2, BM25 39.567919 · [library/enum#utilities-and-decorators:160-32:406-560](https://docs.python.org/release/3.12.8/library/enum.html#utilities-and-decorators): “an enumeration’s __members__, gathering any aliases it finds; if any are found ValueError is raised with the details:

>>> from enum import Enum, unique
>>> @unique
... class Mistake(Enum):
...     ONE = 1
...     TWO = 2
...     THREE = 3
...     FOUR = 3
...
Traceback (most recent call last):
...
ValueError: duplicate values found in <enum 'Mistake'>: FOUR -> THREE

@enum.verify

A class decorator specifically for enumerations. Members from EnumCheck are used to specify which constraints should be checked on the decorated enumeration.

”
- Rank 3, BM25 29.204391 · [library/enum#module-contents:160-32:224-381](https://docs.python.org/release/3.12.8/library/enum.html#module-contents): “STRICT, CONFORM, EJECT, and KEEP which allows for more fine-grained control over how invalid values are dealt with in an enumeration.

auto

Instances are replaced with an appropriate value for Enum members. StrEnum defaults to the lower-cased version of the member name, while other Enums default to 1 and increase from there.

property()

Allows Enum members to have attributes without conflicting with member names. The value and name attributes are implemented this way.

unique()

Enum class decorator that ensures only one name is bound to any one value.

verify()

Enum class decorator that checks user-selectable constraints on an enumeration.

member()

Make obj a member. Can be used as a decorator.

”

**Generated answer:** If an enumeration contains an alias, the @enum.unique decorator raises a ValueError with the details: duplicate values found in <enum 'Mistake'>: FOUR -> THREE.

**Citations:** ["library/enum#utilities-and-decorators:160-32:406-560"]

**Faithfulness annotation:** {"response_sha256": "0c0e050315c274f7f94259175ad5cd355f3fc2db8fff6a8bdef71014c89adf03", "reviewer": "AI-assisted Codex review; human-verified by project author on 2026-11-30", "human_review": "verified 2026-11-30", "correct": false, "correctness_reason": "It identifies ValueError but presents the example's specific member names as the general error details.", "claims": [[{"assertion": "unique raises ValueError with alias details.", "label": "supported", "reason": "The passage says aliases cause ValueError with details."}, {"assertion": "The specific Mistake/FOUR/THREE message applies generally.", "label": "unsupported", "reason": "FOUR -> THREE is the output for the illustrated Mistake enum. The source does not give it as universal error text."}]]}

**Observed cause:** The model correctly identified ValueError but copied the example-specific Mistake/FOUR/THREE diagnostic as though it were the universal error details. All required evidence groups were present in the top-three context.

**Mixed cause:** No retrieval deficit: an overlapping rank-2 chunk contained the supporting unique-decorator passage. The failure is an overgeneralization during generation.

**Oracle-context diagnostic:** Using the stable oracle passage produced a concise, schema-valid answer that states only the supported general behavior. This shows the model can answer correctly, although the original retrieved context was already sufficient, so the held-out failure remains generation-side. Status: answered. Answer: If an enumeration contains an alias, the enum.unique decorator raises a ValueError with the details.

**Proposed improvement:** Prompt and validate for a distinction between normative API behavior and illustrative example output; avoid including example-specific identifiers unless the question asks for them.

## 5. eval-001 · Generation failure

**Question (direct_factual):** What does math.gcd return with no arguments, and what does it return when all its arguments are zero?

**Expected answer:** Both calls return 0.

**Ground-truth support:**
- g1 · [library/math#number-theoretic-and-representation-functions@3153-3244](https://docs.python.org/release/3.12.8/library/math.html#math.gcd): “If all arguments are zero, then the returned value is 0. gcd() without arguments returns 0.”

**Retrieved context:**
- Rank 1, BM25 43.447855 · [library/math#number-theoretic-and-representation-functions:160-32:749-908](https://docs.python.org/release/3.12.8/library/math.html#number-theoretic-and-representation-functions): “For further discussion and two alternative approaches, see the ASPN cookbook recipes for accurate floating-point summation.

math.gcd(*integers)

Return the greatest common divisor of the specified integer arguments. If any of the arguments is nonzero, then the returned value is the largest positive integer that is a divisor of all arguments. If all arguments are zero, then the returned value is 0. gcd() without arguments returns 0.

Added in version 3.5.

Changed in version 3.9: Added support for an arbitrary number of arguments. Formerly, only two arguments were supported.

math.isclose(a, b, *, rel_tol=1e-09, abs_tol=0.0)

”
- Rank 2, BM25 32.343341 · [library/math#number-theoretic-and-representation-functions:160-32:630-781](https://docs.python.org/release/3.12.8/library/math.html#number-theoretic-and-representation-functions): “) < 1. This is used to “pick apart” the internal representation of a float in a portable way.

math.fsum(iterable)

Return an accurate floating-point sum of values in the iterable. Avoids loss of precision by tracking multiple intermediate partial sums.

The algorithm’s accuracy depends on IEEE-754 arithmetic guarantees and the typical case where the rounding mode is half-even. On some non-Windows builds, the underlying C library uses extended precision addition and may occasionally double-round an intermediate sum causing it to be off in its least significant bit.

For further discussion and two alternative approaches, see the ASPN cookbook recipes for accurate floating-point summation.

math.gcd(*integers)

”
- Rank 3, BM25 31.177392 · [library/fractions#module-fractions:160-32:683-825](https://docs.python.org/release/3.12.8/library/fractions.html#module-fractions): “. In addition, Fraction has the following properties and methods:

Changed in version 3.2: The Fraction constructor now accepts float and decimal.Decimal instances.

Changed in version 3.9: The math.gcd() function is now used to normalize the numerator and denominator. math.gcd() always returns an int type. Previously, the GCD type depended on numerator and denominator.

Changed in version 3.11: Underscores are now permitted when creating a Fraction instance from a string, following PEP 515 rules.

Changed in version 3.11: Fraction implements __int__ now to satisfy typing.SupportsInt instance checks.

”

**Generated answer:** math.gcd() without arguments returns 0.

**Citations:** ["library/math#number-theoretic-and-representation-functions:160-32:749-908", "library/math#number-theoretic-and-representation-functions:160-32:749-908"]

**Faithfulness annotation:** {"response_sha256": "33f2e4787d96a08f52924a5f549d2bfba2531ac14d2db315ed3dfdb56163c862", "reviewer": "AI-assisted Codex review; human-verified by project author on 2026-11-30", "human_review": "verified 2026-11-30", "correct": false, "correctness_reason": "The displayed answer covers only the no-argument call. The all-zero case occurs in the claims but is missing from the answer text.", "claims": [[{"assertion": "math.gcd() without arguments returns 0.", "label": "supported", "reason": "The gcd paragraph explicitly gives 0 for a call without arguments."}], [{"assertion": "If all arguments are zero, then the returned value is 0.", "label": "supported", "reason": "The preceding sentence explicitly gives 0 when all inputs are zero."}]]}

**Observed cause:** Both claims were supported and cited, but the displayed answer included only the no-argument case and omitted the all-zero case requested by the question. All required evidence groups were present in the top-three context.

**Mixed cause:** No retrieval deficit: the rank-1 passage supported both requested cases. The failure is answer assembly/completeness.

**Oracle-context diagnostic:** The oracle run again returned only the no-argument case. Direct evidence therefore did not fix the omitted second part, confirming a generation/completeness failure. Status: answered. Answer: gcd() without arguments returns 0.

**Proposed improvement:** Require every substantive validated claim to appear in the displayed answer and add a multi-part question coverage check before accepting the response.

## Recurring weaknesses

- Closely related chunks can displace the exact passage. This caused the primary retrieval failure for the set method contracts. Generator-state facts were available across two retrieved chunks, so that case remains a generation failure.
- When exact evidence was present, the model sometimes reversed a condition, copied example-specific details as a general rule, or omitted one part of a multi-part question.
- Valid citation IDs did not prevent unsupported or contradicted claims.
- Oracle context improved some cases but did not make generation reliable in every trial. Retrieval and generation therefore both contribute to observed error.

Realistic improvements are to retrieve deeper before a small reranking step, favor exact API sections for method-contract questions, validate that every question part has a cited claim, and simplify the output schema that caused many invalid responses. These are post-evaluation recommendations; the frozen held-out results remain unchanged.
