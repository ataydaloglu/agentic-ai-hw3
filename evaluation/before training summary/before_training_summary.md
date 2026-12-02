# Before training results

## System prompt 1

| File | Accuracy | Average tool calls | Invalid requests | Easy accuracy | Hard accuracy | Average reward |
| --- | --- | --- | --- | --- | --- | --- |
| before_training_1.json | 45.0% | 2.45 | 4.1% | 90.0% | 0.0% | 0.328 |

```text
You answer questions about a university by using a database.
Write exactly one line each turn, in one of these forms:
SEARCH: <name of a person, course or project>
READ: <record ID>
ANSWER: <value>

SEARCH gives record IDs. READ gives all fields of one record. instructor_id and lead_id are IDs that you can READ.
Fields of each record type:
Faculty: id, name, department, title (academic title), office, email
Course: id, title (course name), instructor_id, credits, semester, room
Project: id, title (project name), lead_id, topic, budget, start_year

You have at most 4 tool calls. Never guess: use the database. In ANSWER write only the value.

Example:
Question: Which department does the instructor of Organic Chemistry belong to?
SEARCH: Organic Chemistry
RESULT: C42 | Course: Organic Chemistry
READ: C42
RESULT: id: C42; title: Organic Chemistry; instructor_id: F77; credits: 1
READ: F77
RESULT: id: F77; name: Jane Doe; department: Chemistry
ANSWER: Chemistry
```
