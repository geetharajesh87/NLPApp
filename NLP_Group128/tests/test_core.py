from backend.core import Engine, audit_csv

class MockCrossEncoder:
    def __init__(self, scores):
        self.scores = iter(scores)
        self.pairs = []

    def predict(self, pairs, apply_softmax):
        self.pairs.append((pairs,apply_softmax))
        return next(self.scores)

def test_chunks_overlap():
    text=' '.join(str(i) for i in range(1000))
    chunks=Engine.chunks(text)
    assert len(chunks)==3
    assert chunks[0].split()[-100:]==chunks[1].split()[:100]

def test_extract_csv_preserves_headers_and_quoted_values():
    data = b'\xef\xbb\xbfCVE,Description\nCVE-2025-1234,"An issue, with a comma"\n'

    extracted = Engine.__new__(Engine).extract('records.csv',data)

    assert extracted == [(1,'Row 2: CVE: CVE-2025-1234; Description: An issue, with a comma')]

def test_ingest_indexes_short_csv_rows():
    class Embedder:
        def encode(self, documents, normalize_embeddings):
            class Vectors(list):
                def tolist(self):
                    return list(self)

            return Vectors([[0.1,0.2] for _ in documents])

    class Collection:
        def upsert(self, **kwargs):
            self.values = kwargs

    engine = Engine.__new__(Engine)
    engine.embedder = Embedder()
    engine.collection = Collection()

    count = engine.ingest('records.csv',b'Name,Status\nCVE-1,Open\n')

    assert count == 1
    assert 'Name: CVE-1' in engine.collection.values['documents'][0]
    assert 'Status: Open' in engine.collection.values['documents'][0]

def test_extract_csv_requires_named_headers():
    import pytest

    with pytest.raises(ValueError,match='header row'):
        Engine.__new__(Engine).extract('records.csv',b',Value\nx,y\n')

def test_extract_reports_unsupported_filename():
    import pytest

    with pytest.raises(ValueError,match=r'notes\.rtf.*PDF, TXT, CSV'):
        Engine.__new__(Engine).extract('notes.rtf',b'content')

def test_audit():
    r={'question':'q','confidence':'Low','groundedness':0,'retry_count':0,'filtered_ratio':0,'elapsed_seconds':1,'grades':[],'claims':[]}
    assert 'filtered_ratio' in audit_csv(r)

def test_grade_uses_cross_encoder_relevance():
    engine = Engine.__new__(Engine)
    engine.nli = MockCrossEncoder([[[.1,.8,.1],[.1,.2,.7]]])
    chunks = [
        {'id':'chunk-1','text':'first','similarity':.1},
        {'id':'chunk-2','text':'second','similarity':.99},
    ]

    grades = engine.grade('query',chunks,threshold=.6)

    assert [x['grade'] for x in grades] == ['Relevant','Irrelevant']
    assert [x['relevance'] for x in grades] == [.8,.2]
    assert engine.nli.pairs[0] == ([('first','query'),('second','query')],True)

def test_verify_checks_only_the_cited_source_and_records_chunk():
    engine = Engine.__new__(Engine)
    engine.nli = MockCrossEncoder([[[.1,.7,.2],[.1,.9,.0]]])
    evidence = [
        {'id':'chunk-1','text':'first evidence'},
        {'id':'chunk-2','text':'second evidence'},
    ]

    score, checks = engine.verify('Supported statement [1].',evidence)

    assert score == 1
    assert checks == [{
        'claim':'Supported statement [1].',
        'entailment':.7,
        'supported':True,
        'supporting_chunk_id':'chunk-1',
        'citation_checks':[{
            'citation':'[1]',
            'chunk_id':'chunk-1',
            'entailment':.7,
            'supported':True,
        }],
        'verified_claim':'Supported statement [1].',
    }]
    assert engine.nli.pairs[0] == (
        [('first evidence','Supported statement .')],
        True,
    )

def test_verify_does_not_use_uncited_supporting_chunk():
    engine = Engine.__new__(Engine)
    engine.nli = MockCrossEncoder([[[.1,.2,.7]]])
    evidence = [
        {'id':'chunk-1','text':'cited but unsupported evidence'},
        {'id':'chunk-2','text':'uncited supporting evidence'},
    ]

    score, checks = engine.verify('Statement [1].',evidence)

    assert score == 0
    assert checks[0]['supported'] is False
    assert checks[0]['supporting_chunk_id'] is None
    assert checks[0]['citation_checks'][0]['chunk_id'] == 'chunk-1'
    assert engine.nli.pairs[0] == ([('cited but unsupported evidence','Statement .')],True)

def test_filtered_answer_keeps_citations(monkeypatch):
    engine = Engine.__new__(Engine)
    engine.nli = MockCrossEncoder([
        [[.1,.9,.0]],
        [[.1,.9,.0],[.1,.2,.7]],
        [[.1,.2,.7]],
    ])
    evidence = [{
        'id':'chunk-1',
        'text':'evidence text',
        'metadata':{'source':'source.pdf','page':1},
        'similarity':.5,
    }]
    monkeypatch.setattr(engine,'retrieve',lambda query,k:evidence)
    monkeypatch.setattr(engine,'llm',lambda prompt,model:'Supported statement [1]. Unsupported statement [2].')

    result = engine.run('question',retries=0)

    assert result['answer'] == 'Supported statement [1].'
    assert result['claims'][0]['supporting_chunk_id'] == 'chunk-1'

def test_run_removes_citations_not_supported_by_their_sources(monkeypatch):
    engine = Engine.__new__(Engine)
    engine.nli = MockCrossEncoder([
        [[.1,.8,.1],[.1,.9,.0]],
        [[.1,.2,.7],[.1,.9,.0]],
    ])
    evidence = [
        {'id':'chunk-1','text':'unrelated evidence one','metadata':{'source':'one.pdf','page':1},'similarity':.5},
        {'id':'chunk-2','text':'supporting evidence two','metadata':{'source':'two.pdf','page':1},'similarity':.5},
    ]
    monkeypatch.setattr(engine,'retrieve',lambda query,k:evidence)
    monkeypatch.setattr(engine,'llm',lambda prompt,model:'Supported statement [1][2].')

    result = engine.run('question',retries=0)

    assert result['answer'] == 'Supported statement [2].'
    assert result['claims'][0]['citation_checks'] == [
        {'citation':'[1]','chunk_id':'chunk-1','entailment':.2,'supported':False},
        {'citation':'[2]','chunk_id':'chunk-2','entailment':.9,'supported':True},
    ]
    assert engine.nli.pairs[1][0] == [
        ('unrelated evidence one','Supported statement .'),
        ('supporting evidence two','Supported statement .'),
    ]

def test_audit_csv_includes_chunk_ids_and_relevance():
    result = {
        'question':'q','confidence':'Low','groundedness':0,'retry_count':0,
        'filtered_ratio':0,'elapsed_seconds':1,
        'grades':[{
            'attempt':1,'query':'q','id':'chunk-1','metadata':{'source':'a.pdf','page':1},
            'similarity':.2,'relevance':.8,'grade':'Relevant',
        }],
        'claims':[{
            'claim':'Claim [1].','entailment':.8,'supported':True,
            'supporting_chunk_id':'chunk-1',
            'verified_claim':'Claim [1].',
            'citation_checks':[{'citation':'[1]','chunk_id':'chunk-1','entailment':.8,'supported':True}],
        }],
    }

    audit = audit_csv(result)

    assert 'chunk_id' in audit and 'relevance' in audit
    assert 'supporting_chunk_id' in audit and 'chunk-1' in audit
    assert 'citation_checks' in audit and 'verified_claim' in audit
