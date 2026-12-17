pystorm API reference
=====================

.. automodule:: pystorm

Connecting
----------

.. autofunction:: pystorm.connect

.. autoclass:: pystorm.Database
   :members:

.. autoclass:: pystorm.ConnectionSpec
   :members: resolve, location

.. automodule:: pystorm.info
   :members: DatabaseInfo, ProcessingStep, rep_ranges

Several databases
-----------------

.. automodule:: pystorm.dbset

.. autofunction:: pystorm.connect_many

.. autoclass:: pystorm.DatabaseSet
   :members:

.. autoclass:: pystorm.MultiQuery
   :members: statements, to_sql, fetch

Querying
--------

.. automodule:: pystorm.query
   :members: Query

.. automodule:: pystorm.filters
   :members:

Groupings
---------

.. automodule:: pystorm.groupings

Run selection
-------------

.. automodule:: pystorm.runs
   :members:

Positions
---------

.. automodule:: pystorm.geo
   :members: interpolate_position, add_current_location

Schema
------

.. automodule:: pystorm.schema
   :members:

Backends
--------

.. automodule:: pystorm.backends

.. autoclass:: pystorm.backends.Backend
   :members:

.. autoclass:: pystorm.backends.Dialect
   :members:

.. autoclass:: pystorm.backends.MariaDBBackend
   :members:

.. autoclass:: pystorm.backends.SQLiteBackend
   :members:

Input files
-----------

.. automodule:: pystorm._parser.grammar
   :members:

.. automodule:: pystorm._parser.parser
   :members: parse, parse_file, parse_paths, PATHS

.. automodule:: pystorm._parser.inputs
   :members:

.. automodule:: pystorm._parser.cache
   :members: default_cache_dir, clear_cache, fingerprint, CacheOption

.. automodule:: pystorm._parser.lexer
   :members: tokenize, TokenType, ParseError

.. autoclass:: pystorm._parser.lexer.Token

Errors
------

.. automodule:: pystorm.errors
   :members:
