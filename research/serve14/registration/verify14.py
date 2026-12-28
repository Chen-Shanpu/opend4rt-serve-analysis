"""Exercise the offline file, including pixel and XYZ integrity in Chromium."""
from pathlib import Path
from playwright.sync_api import sync_playwright
from build14 import D, OUT

with sync_playwright() as pw:
    browser = pw.chromium.launch(headless=True)
    page = browser.new_page(viewport={'width':1440,'height':860})
    def until(expr):
        for _ in range(250):
            if page.evaluate(expr):return
            page.wait_for_timeout(40)
        raise AssertionError(expr)
    errors=[]
    page.on('pageerror',lambda err:errors.append(str(err)))
    net=[]
    page.on('request',lambda request:net.append(request.url[:60]) if request.url.startswith('http') else None)
    page.context.set_offline(True)
    page.goto(OUT.as_uri(),wait_until='load')
    until("current?.i===14 && !!raster")
    page.screenshot(path=str(D/'preview14.png'))
    canvas=page.locator('#cloud')
    assert page.evaluate('trajectory && meta.fit.anchors.length===14 && meta.frames.every(f=>f.track.length===14) && Math.abs(meta.fit.angle-42.198)<.001')
    page.locator('#scene').click()
    until('!dirty && !trajectory')
    baseline=canvas.screenshot()
    box=canvas.bounding_box()
    x=box['x']+box['width']*.5
    y=box['y']+box['height']*.5
    page.mouse.move(x,y)
    page.mouse.down()
    page.mouse.move(x-61,y-12,steps=5)
    page.mouse.up()
    page.mouse.wheel(0,-110)
    until('scale>1 && yaw<-.09 && !dirty')
    page.screenshot(path=str(D/'rotated14.png'))
    assert canvas.screenshot()!=baseline
    page.locator('#reset').click()
    until('scale===1 && yaw===-.032 && !dirty')
    assert canvas.screenshot()==baseline
    page.locator('#play').click()
    until('current.i!==14')
    page.locator('#play').click()
    page.keyboard.press('End')
    until('current.i===31')
    assert '37' in page.locator('#id').inner_text()
    page.keyboard.press('Home')
    until('current.i===0')
    page.locator('#next').click()
    until('current.i===1')
    page.locator('#prev').click()
    until('current.i===0')
    page.locator('#expand').click()
    assert not page.locator('aside').is_visible()
    page.keyboard.press('Escape')
    assert page.locator('aside').is_visible()
    for i in range(32):
        page.locator('#seek').evaluate("(el,i)=>{el.value=i;el.dispatchEvent(new Event('input'))}",i)
        until(f'current.i==={i} && !dirty')
        assert page.evaluate('''async ()=>{
        const hash=async d=>[...new Uint8Array(await crypto.subtle.digest("SHA-256",d))].map(v=>v.toString(16).padStart(2,'0')).join('');
        const f=JSON.parse($('f'+current.i).textContent);
        if((await hash(current.pos.buffer))!==f.sha)return false;
        const a=document.createElement('canvas');
        a.width=672;a.height=336;
        const ctx=a.getContext('2d');ctx.drawImage(current.pic,0,0);
        const raw=ctx.getImageData(0,0,a.width,a.height).data;
        const rgb=new Uint8Array(a.width*a.height*3);
        for(let k=0,j=0;k<raw.length;k+=4){rgb[j++]=raw[k];rgb[j++]=raw[k+1];rgb[j++]=raw[k+2]}
        return (await hash(rgb))===f.image_sha
        }'''),i
    page.locator('#path').click()
    until('trajectory && !dirty')
    page.evaluate('seekTo(14)')
    page.set_viewport_size({'width':390,'height':844})
    until('current.i===14 && !dirty && cloud.width<400')
    page.screenshot(path=str(D/'mobile14.png'),full_page=True)
    assert page.evaluate("document.documentElement.scrollWidth<=390")
    assert not errors and not net, (errors,net)
    print('32/32 XYZ and RGB verified. Drag, zoom, reset, play, seek, wide, mobile, offline passed.')
    browser.close()
