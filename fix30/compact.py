"""Use a single indexed key and a packed vector to reduce point lookup overhead."""
def pack(db):
    db.execute("""CREATE TABLE lookup_vectors AS
        SELECT desynpuf_id || ':' || clm_id AS lookup_key,
               list_pack(*COLUMNS(* EXCLUDE (desynpuf_id, clm_id))) AS vector
        FROM features""")
    db.execute("CREATE UNIQUE INDEX vector_key ON lookup_vectors(lookup_key)")
    db.execute("CREATE TABLE keys30 AS SELECT desynpuf_id,clm_id FROM features")
    db.execute("CREATE TABLE layout30 AS SELECT * FROM features LIMIT 0")
    db.execute("DROP TABLE features")
