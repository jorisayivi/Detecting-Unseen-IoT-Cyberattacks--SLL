"""Wait for CPU preparation, verify saved arrays, and submit one GPU chunk."""
import argparse
import ast
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import struct
import time

import requests
from kaggle.api.kaggle_api_extended import KaggleApi, ApiListKernelSessionOutputRequest

REQUIRED={'features.npy','family.npy','hash.npy','split.npy','attack.npy',
          'source_file.npy','source_row.npy','multiplicity.npy','metadata.json',
          'platform_manifest.json','_SUCCESS'}
EXPECTED_REVISION='dac6afc7c1f6242202abf6059932e4c4d166e662'


def report(path,**record):
    record['updated_utc']=datetime.now(timezone.utc).isoformat()
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(record,indent=2))
    temporary.replace(path)
    print(json.dumps(record),flush=True)


def output_files(api,reference):
    owner,slug,version=api.parse_kernel_string(reference)
    result={};token=None
    while True:
        request=ApiListKernelSessionOutputRequest()
        request.user_name=owner;request.kernel_slug=slug
        request.version_label=api._kernel_version_label(version)
        request.page_size=200
        if token:request.page_token=token
        with api.build_kaggle_client() as client:
            response=client.kernels.kernels_api_client.list_kernel_session_output(request)
        result.update({item.file_name:item for item in response.files or []})
        token=response.next_page_token
        if not token:return result


def read_small(url,limit=1_000_000):
    # Signed URLs stay in memory and are never written to logs or receipts.
    with requests.get(url,stream=True,timeout=60) as response:
        if response.status_code not in (200,206):
            raise RuntimeError(f'Output download returned HTTP {response.status_code}')
        chunks=[];size=0
        for chunk in response.iter_content(65536):
            size+=len(chunk)
            if size>limit:raise ValueError('Receipt exceeds its expected size')
            chunks.append(chunk)
        return b''.join(chunks)


def numpy_header(prefix):
    if prefix[:6]!=b'\x93NUMPY':raise ValueError('Saved array is not a NumPy file')
    version=prefix[6]
    if version==1:offset=10;length=struct.unpack('<H',prefix[8:10])[0]
    elif version in (2,3):offset=12;length=struct.unpack('<I',prefix[8:12])[0]
    else:raise ValueError('Unsupported NumPy header version')
    if offset+length>len(prefix):raise ValueError('Saved array header is incomplete')
    return ast.literal_eval(prefix[offset:offset+length].decode('utf-8').strip()),offset+length


def inspect_array(item,expected_shape,expected_dtype):
    with requests.get(item.url,headers={'Range':'bytes=0-4095'},stream=True,timeout=60) as response:
        if response.status_code not in (200,206):
            raise RuntimeError(f'Array header request returned HTTP {response.status_code}')
        prefix=next(response.iter_content(4096),b'')
        header,offset=numpy_header(prefix)
        if header['shape']!=expected_shape or header['descr']!=expected_dtype or header['fortran_order']:
            raise ValueError(f'Unexpected array layout for {item.file_name}')
        count=1
        for dimension in expected_shape:count*=dimension
        width=16 if expected_dtype=='|V16' else int(expected_dtype[2:])
        expected_bytes=offset+count*width
        content_range=response.headers.get('Content-Range')
        actual_bytes=int(content_range.rsplit('/',1)[1]) if content_range else int(response.headers['Content-Length'])
        if actual_bytes!=expected_bytes:raise ValueError(f'Saved array is truncated: {item.file_name}')
        return dict(shape=list(expected_shape),dtype=expected_dtype,bytes=actual_bytes)


def verify(api,reference):
    files=output_files(api,reference)
    missing=sorted(name for name in REQUIRED if 'prepared_v1/'+name not in files)
    if missing:raise ValueError('Saved preparation is incomplete; missing: '+', '.join(missing))
    raw=read_small(files['prepared_v1/metadata.json'].url)
    metadata=json.loads(raw)
    manifest=json.loads(read_small(files['prepared_v1/platform_manifest.json'].url))
    if (metadata['source_revision']!=EXPECTED_REVISION or metadata['subset_for_testing_only']
        or metadata['model_statistics_fitted'] or len(metadata['features'])!=37
        or hashlib.sha256(raw).hexdigest()!=manifest['prepared_metadata_sha256']):
        raise ValueError('Prepared metadata does not match the declared full-data protocol')
    n=metadata['retained_unique_records'];arrays={}
    expected={'features.npy':((n,37),'<f8'),'family.npy':((n,),'<i2'),
              'attack.npy':((n,),'<i2'),'hash.npy':((n,),'|V16'),
              'split.npy':((n,),'|u1'),'source_file.npy':((n,),'<i2'),
              'source_row.npy':((n,),'<i8'),'multiplicity.npy':((n,),'<i8')}
    for name,(shape,dtype) in expected.items():
        arrays[name]=inspect_array(files['prepared_v1/'+name],shape,dtype)
    return dict(reference=reference,source_records=metadata['source_records'],
                retained_unique_records=n,metadata_sha256=manifest['prepared_metadata_sha256'],arrays=arrays)


def main(args):
    if args.state.exists():
        previous=json.loads(args.state.read_text())
        if previous.get('phase') in {'gpu_submitted','submitting_gpu'}:
            print('GPU submission already recorded or in progress; not submitting twice.',flush=True)
            return
    api=KaggleApi();api.authenticate()
    deadline=time.monotonic()+args.hours*3600
    while time.monotonic()<deadline:
        status=api.kernels_status(args.prepared).status
        state=str(status).split('.')[-1]
        report(args.state,phase='waiting_for_preparation',prepared=args.prepared,status=state)
        if state=='COMPLETE':break
        if state not in {'RUNNING','QUEUED'}:raise RuntimeError('CPU preparation ended with status '+state)
        time.sleep(min(args.poll_seconds,60))
    else:raise TimeoutError('Preparation monitoring time budget expired')
    receipt=verify(api,args.prepared)
    (args.state.parent/'verified_preparation.json').write_text(json.dumps(receipt,indent=2))
    metadata_path=args.job/'kernel-metadata.json'
    metadata=json.loads(metadata_path.read_text())
    metadata['kernel_sources']=[args.prepared]
    metadata_path.write_text(json.dumps(metadata,indent=2)+'\n')
    report(args.state,phase='submitting_gpu',prepared=args.prepared,gpu=metadata['id'])
    result=api.kernels_push(str(args.job),timeout='39600',acc='NvidiaTeslaT4')
    if result.error or result.invalid_kernel_sources:
        raise RuntimeError('GPU submission rejected: '+str(result.error or result.invalid_kernel_sources))
    report(args.state,phase='gpu_submitted',prepared=args.prepared,gpu=metadata['id'],
           gpu_url=result.url,version=result.version_number,prepared_records=receipt['retained_unique_records'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared',required=True,help='Pinned owner/notebook/version')
    parser.add_argument('--job',required=True,type=Path)
    parser.add_argument('--state',required=True,type=Path)
    parser.add_argument('--hours',type=float,default=4)
    parser.add_argument('--poll-seconds',type=int,default=30)
    args=parser.parse_args()
    try:main(args)
    except Exception as error:
        # Exception text is omitted because HTTP exceptions can contain signed URLs.
        report(args.state,phase='stopped',error_type=type(error).__name__,
               message='Pipeline stopped; inspect preparation status and sanitized receipts before retrying.')
        raise SystemExit(1)
