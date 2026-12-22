"""ICE, through its running server and never by importing it: the server answers LSREP's three calls under /lsrep.

    lsrep run http://localhost:8000/lsrep --suite lite --out runs/ice

ICE v3 as evaluated in the paper has no such address: its numbers are checked from the saved records (`lsrep paper`).
The packaged ICE app is to serve it."""
