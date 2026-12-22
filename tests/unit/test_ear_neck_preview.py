from pathlib import Path
import subprocess


def test_board_preview_is_not_a_stereo_observation(tmp_path):
    binary = tmp_path / "preview"
    subprocess.run(["cc", "-std=c99", "-Wall", "-Wextra", "-Werror", "-Iedge/dualvisiond",
                    "-x", "c", "-", "-lm", "-o", binary], check=True, text=True,
                   cwd=Path(__file__).resolve().parents[2], input=r"""
#include "ear_neck_preview.h"
#include <assert.h>
int main(void) {
    double m[468][2]={[4]={320,170},[6]={320,130},[175]={320,250},
      [454]={405,160},[234]={235,160},[356]={400,130},[127]={240,130},
      [397]={380,230},[172]={260,230}};
    dv_view_landmarks_t v={.face_ok=true,.image_w=640,.image_h=480};
    v.pts25_conf[4]=v.pts25_conf[12]=1;
    dv_ear_neck_preview(&v,m);
    dv_status_snapshot_t s={0};
    dv_add_preview(&v,s.cam0_uv,s.cam0_conf,&s.preview_mask[0]);
    assert(s.preview_mask[0]==(1023u<<15));
    for(int i=15;i<25;i++) assert(!v.pts25_conf[i] && s.cam0_conf[i]==.35);
    assert(s.cam0_uv[15][0]>s.cam0_uv[17][0]);
    assert(s.cam0_uv[19][1]>s.cam0_uv[20][1]);
    s.cam0_conf[15]=1;
    dv_add_preview(&v,s.cam0_uv,s.cam0_conf,&s.preview_mask[0]);
    assert(!(s.preview_mask[0]&(1u<<15)) && s.cam0_conf[15]==1);
    v.image_h=280;
    m[4][0]=400;
    dv_ear_neck_preview(&v,m);
    assert(!(v.preview_mask&((3u<<15)|(1u<<19))));
    v.face_ok=false;
    dv_ear_neck_preview(&v,m);
    assert(!v.preview_mask);
}
""")
    subprocess.run([binary], check=True)
