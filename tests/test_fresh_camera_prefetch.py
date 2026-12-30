import asyncio,io,threading
from types import SimpleNamespace
from unittest.mock import MagicMock
import numpy as np,pytest
from PIL import Image
from bridge.client import UnityBridgeClient
import bridge.server as srv
from tests.test_physics_clock import snapshot


@pytest.fixture
def camera_server(monkeypatch):
    for key in ['latest_camera_frames','latest_frame_timestamps_by_id','latest_frame_ids_by_id','camera_frame_queues','camera_drop_count','camera_decode_in_flight','last_camera_arrival_time']:
        monkeypatch.setattr(srv,key,{})
    monkeypatch.setattr(srv,'latest_camera_frame',None);monkeypatch.setattr(srv,'latest_frame_id',None)
    return srv


async def asgi_get(path,query=b''):
    messages=[]
    async def receive():return {'type':'http.request','body':b'','more_body':False}
    async def send(message):messages.append(message)
    scope={'type':'http','asgi':{'version':'3.0'},'http_version':'1.1','method':'GET','scheme':'http',
        'path':path,'raw_path':path.encode(),'root_path':'','query_string':query,'headers':[],
        'server':('test',80),'client':('test',123)}
    await srv.app(scope,receive,send)
    start=next(m for m in messages if m['type']=='http.response.start')
    body=b''.join(m.get('body',b'') for m in messages if m['type']=='http.response.body')
    return SimpleNamespace(status_code=start['status'],content=body,headers={k.decode():v.decode() for k,v in start['headers']})


def test_conditional_raw_wait_yields_to_controls_and_binds_new_pixels_to_new_clock(camera_server):
    stream=io.BytesIO();Image.fromarray(np.full((8,8,3),128,np.uint8)).save(stream,format='JPEG');jpeg=stream.getvalue()
    async def run():
        await srv._decode_and_store_camera_frame(jpeg,'1.0','1','front_center')
        request=asyncio.create_task(asgi_get('/api/camera/latest/raw',b'after_frame_id=1&wait_ms=100'))
        await asyncio.sleep(.003)
        health=await srv.health_check()
        assert health and not request.done()
        clock=snapshot('camera',2,302,1.02,simulation_time_s=1.033)
        await srv._decode_and_store_camera_frame(jpeg,'1.033','2','front_center',unity_frame_count='302',unity_time='1.033',capture_clock_json=clock)
        response=await request
        assert response.status_code==200
        # requests exposes case-insensitive headers; adapt the ASGI header map.
        from requests.structures import CaseInsensitiveDict
        response.headers=CaseInsensitiveDict(response.headers)
        image,stamp,fid,meta=UnityBridgeClient._parse_raw_camera_response(response)
        assert fid==2 and stamp==pytest.approx(1.033) and image.shape==(8,8,3)
        assert meta['source_frame_id']==2 and meta['capture_clock_json']==clock
    asyncio.run(run())


def test_unchanged_frame_is_empty_204_without_resending_pixels(camera_server):
    async def run():
        srv.latest_frame_ids_by_id['front_center']=7;srv.latest_camera_frames['front_center']=np.zeros((2,2,3),np.uint8)
        response=await asgi_get('/api/camera/latest/raw',b'after_frame_id=7&wait_ms=0')
        assert response.status_code==204 and response.content==b''
        legacy=await asgi_get('/api/camera/latest/raw')
        assert legacy.status_code==200 and len(legacy.content)==12
    asyncio.run(run())


def fresh_client():
    c=UnityBridgeClient.__new__(UnityBridgeClient)
    c.require_new_camera_prefetch_frames=True;c._cam_lock=threading.Lock();c._cam_ready=threading.Event();c._cam_stop=threading.Event()
    c._cam_slot=None;c._prefetch_camera_id='front_center';c._cam_thread=SimpleNamespace(is_alive=lambda:True)
    c._sync_get_latest_camera_frame_with_metadata=MagicMock(side_effect=AssertionError('unexpected duplicate synchronous fetch'))
    return c


def test_empty_prefetch_slot_yields_without_duplicate_sync_fetch():
    c=fresh_client();assert c.get_latest_camera_frame_with_metadata() is None
    item=(np.zeros((1,1,3),np.uint8),1.,7,{})
    c._cam_slot=item;c._cam_ready.set()
    assert c.get_latest_camera_frame_with_metadata() is item
    assert c._cam_slot is None and not c._cam_ready.is_set()
    c._sync_get_latest_camera_frame_with_metadata.assert_not_called()


def test_conditional_204_does_not_fallback_to_json():
    c=UnityBridgeClient.__new__(UnityBridgeClient);c.use_raw_camera=True;c.base_url='http://test'
    response=SimpleNamespace(status_code=204,close=MagicMock())
    session=SimpleNamespace(get=MagicMock(return_value=response))
    assert c._sync_get_latest_camera_frame_with_metadata('front_center',session=session,after_frame_id=7,wait_ms=50) is None
    response.close.assert_called_once_with()
    assert session.get.call_count==1
    assert session.get.call_args.kwargs['params']==dict(camera_id='front_center',after_frame_id=7,wait_ms=50)


@pytest.mark.parametrize('fresh',[False,True])
@pytest.mark.parametrize('camera,wait_ms',[('front_center',100),('top_down',50)])
def test_worker_requests_new_frame_only_in_camera_feedback_mode(fresh,camera,wait_ms):
    c=fresh_client();c.require_new_camera_prefetch_frames=fresh;c._new_bridge_session=lambda:object();c._cam_thread=None
    c._prefetch_camera_id = camera
    calls=[]
    def fetch(cam,**kw):
        calls.append(kw)
        if len(calls)==2:c._cam_stop.set();return None
        return(np.zeros((1,1,3),np.uint8),1.,7,{})
    c._sync_get_latest_camera_frame_with_metadata=fetch;c._camera_prefetch_loop()
    assert len(calls)==2 and c._cam_slot[2]==7
    if fresh:
        assert calls[0]['after_frame_id'] is None and calls[1]['after_frame_id']==7
        assert calls[1]['wait_ms']==wait_ms
    else:assert all(set(x)=={'session'} for x in calls)


@pytest.mark.parametrize('shape', [(480, 640, 3), (720, 1280, 3)])
def test_conditional_front_stream_preserves_pixels_and_metadata(shape):
    import base64
    from requests import Response
    from urllib3.response import HTTPResponse

    data = np.arange(np.prod(shape), dtype=np.uint8).reshape(shape)
    clock = snapshot('camera', 8, 21, 1.04)
    response = Response()
    response.status_code = 200
    response.headers.update({
        "X-AV-Shape": ",".join(map(str, shape)),
        "X-AV-Frame-Id": "8", "X-AV-Timestamp": "1.054", "X-AV-Unity-Frame-Count": "21",
        "X-AV-Capture-Physics-Clock-B64": base64.b64encode(clock.encode()).decode(),
    })
    response.raw = HTTPResponse(body=io.BytesIO(data.tobytes()), preload_content=False)
    response.close = MagicMock(wraps=response.close)
    session = SimpleNamespace(get=MagicMock(return_value=response))
    c = UnityBridgeClient.__new__(UnityBridgeClient)
    c.use_raw_camera = True
    c.base_url = 'http://test'
    pixels, stamp, fid, meta = c._sync_get_latest_camera_frame_with_metadata(
        'front_center', session=session, after_frame_id=7, wait_ms=100)
    assert session.get.call_args.kwargs['stream'] is True
    assert (stamp, fid, meta['unity_frame_count'], meta['capture_clock_json']) == (1.054, 8, 21, clock)
    np.testing.assert_array_equal(pixels, data)
    assert pixels.flags.writeable
    response.close.assert_called_once_with()


def test_stream_failure_releases_connection_without_publishing_partial_image():
    from requests.exceptions import ChunkedEncodingError
    c = UnityBridgeClient.__new__(UnityBridgeClient)
    c.use_raw_camera = True
    c.base_url = 'http://test'
    def broken(chunk_size):
        yield b'partial'
        raise ChunkedEncodingError()
    response = SimpleNamespace(status_code=200, iter_content=broken, close=MagicMock())
    session = SimpleNamespace(get=MagicMock(return_value=response))
    assert c._sync_get_latest_camera_frame_with_metadata(
        'front_center', session=session, after_frame_id=7, wait_ms=100) is None
    response.close.assert_called_once_with()
    assert session.get.call_count == 1
