# pystorm

Analyze simulation output stored in star-schema MariaDB databases.

- **Query** fact tables with their dimensions joined in, using filters
  checked against the schema, or write raw SQL.
- **Compare** runs across several databases, such as the design points of a
  DOE, with schema differences detected and reported.
- **Locate** moving assets at any time by interpolating their movement segments.
- **Read** the simulation's `.dat` input files into nested dicts through
  grammars declared in Python.

Runs on Python 3.7 (Anaconda 2019.10).
