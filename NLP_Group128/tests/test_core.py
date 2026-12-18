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

def test_verify_preserves_citations_and_records_best_chunk():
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
        'entailment':.9,
        'supported':True,
        'supporting_chunk_id':'chunk-2',
    }]
    assert engine.nli.pairs[0] == (
        [('first evidence','Supported statement .'),('second evidence','Supported statement .')],
        True,
    )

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
        }],
    }

    audit = audit_csv(result)

    assert 'chunk_id' in audit and 'relevance' in audit
    assert 'supporting_chunk_id' in audit and 'chunk-1' in audit
