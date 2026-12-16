import json
import streamlit as st
from backend.core import Engine, audit_csv
st.set_page_config(page_title='CyberShield-RAG',layout='wide')
st.title('CyberShield-RAG | Group 128')
st.caption('Self-corrective cybersecurity threat intelligence retrieval')
@st.cache_resource
def engine(): return Engine()
with st.sidebar:
    st.header('Ingest evidence')
    files=st.file_uploader('PDF, TXT, PNG, JPG',type=['pdf','txt','png','jpg','jpeg'],accept_multiple_files=True)
    retries=st.slider('Maximum query rewrites',1,3,2)
    threshold=st.slider('Relevance cosine threshold',0.1,0.9,0.35,0.05)
    k=st.slider('Top-k',2,12,5)
    model=st.text_input('Ollama model','llama3.1:8b')
    if st.button('Index uploaded files',type='primary'):
        try:
            db=engine(); counts={f.name:db.ingest(f.name,f.getvalue()) for f in files or []}
            st.success(f'Indexed {sum(counts.values())} chunks');st.json(counts)
        except Exception as e: st.error(str(e))
st.write('Ask about a CVE, incident, mitigation, or advisory in your uploaded corpus.')
question=st.text_input('Threat intelligence question',placeholder='What mitigations are recommended for the vulnerability?')
if st.button('Run corrective RAG',disabled=not question.strip()):
    status=st.status('Executing correction graph',expanded=True)
    def update(event): status.write(f"{event['node']}: {event['detail']}")
    try:
        result=engine().run(question,retries,k,threshold,model,update)
        status.update(label='Workflow completed',state='complete')
        st.session_state['result']=result
    except Exception as e:
        status.update(label='Workflow failed',state='error');st.error(str(e))
if 'result' in st.session_state:
    r=st.session_state['result'];left,right=st.columns(2)
    with left:
        st.subheader('Verified Final Answer')
        st.metric('Confidence',r['confidence']);st.metric('Groundedness',f"{r['groundedness']:.0%}")
        st.write(r['answer']);st.write('Evidence sources');st.json(r['sources'])
    with right:
        st.subheader('Self-Correction & Grading Audit Log')
        st.write('State transitions');st.dataframe(r['events'],use_container_width=True)
        st.write('Chunk relevance');st.dataframe([{'source':x['metadata']['source'],'page':x['metadata']['page'],'similarity':x['similarity'],'grade':x['grade'],'attempt':x['attempt']} for x in r['grades']],use_container_width=True)
        st.write('Rewritten queries');st.write(r['rewrites'] or 'None')
        st.write('Claim checks');st.dataframe(r['claims'],use_container_width=True)
        st.metric('Filtered ratio',f"{r['filtered_ratio']:.0%}")
    st.download_button('Download JSON audit',json.dumps(r,indent=2),file_name='audit.json',mime='application/json')
    st.download_button('Download CSV audit',audit_csv(r),file_name='audit.csv',mime='text/csv')
