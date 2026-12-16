from backend.core import Engine, audit_csv

def test_chunks_overlap():
    text=' '.join(str(i) for i in range(1000))
    chunks=Engine.chunks(text)
    assert len(chunks)==3
    assert chunks[0].split()[-100:]==chunks[1].split()[:100]

def test_audit():
    r={'question':'q','confidence':'Low','groundedness':0,'retry_count':0,'filtered_ratio':0,'elapsed_seconds':1,'grades':[],'claims':[]}
    assert 'filtered_ratio' in audit_csv(r)
