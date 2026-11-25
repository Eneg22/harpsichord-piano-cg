"""切り分け: 固定ジョイント(JOINT_FIXED)の子リンクの接触が解かれない件(H2 で発見)。

実行: .venv/bin/python tests/smoke/repro_fixed_link_contact.py
同じ形の物体(固定 base → 直動ジョイント → fixed の子リンクにだけ衝突形状)を床に落とし、条件を 1 つずつ変える。
"""
import pybullet as p, os, sys
import tempfile
TMP = tempfile.mkdtemp()  # URDF の一時置き場(リポジトリに書かない)

def world():
    cid = p.connect(p.DIRECT); p.setGravity(0,0,-9.81); p.setTimeStep(1e-3)
    floor = p.createMultiBody(0, p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.05,0.05,0.01]), -1, [0,0,0])
    return cid, floor

def finish(name, b, floor, link):
    for _ in range(500): p.stepSimulation()
    # 子リンクの衝突形状の下端の高さ(床の上面 = 0.01)。AABB は最大座標系でも使える
    try:
        z = p.getAABB(b, link)[0][2] - 0.01
    except p.error:
        z = float("nan")  # 最大座標系では getAABB が使えない → 力だけで判定
    f = sum(pt[9] for pt in p.getContactPoints(floor, b))
    # 判定: 重さ(約 0.1 N)を床が支えていれば「止まる」、床より 0.1 m 以上下なら「すり抜け」、それ以外は判定不能
    ok = "止まる" if f > 0.05 else ("すり抜け" if z < -0.1 else "判定不能(動かない/位置が取れない)")
    print(f"{name:58s} 下端-床={z*1e3:+8.2f} mm force={f:.4f} {ok}")
    p.disconnect()

def mb(child_joint=p.JOINT_FIXED, child_mass=0.001, inertia=None, base_mass=0, parent_joint=p.JOINT_PRISMATIC,
       one_link=False, filt=None, maximal=False):
    cid, floor = world()
    dcol = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.005]*3)
    if one_link:  # base に直接 fixed の子リンク 1 つ
        b = p.createMultiBody(base_mass, -1, -1, [0,0,0.03], linkMasses=[child_mass], linkCollisionShapeIndices=[dcol],
            linkVisualShapeIndices=[-1], linkPositions=[[0,0,0]], linkOrientations=[[0,0,0,1]],
            linkInertialFramePositions=[[0,0,0]], linkInertialFrameOrientations=[[0,0,0,1]],
            linkParentIndices=[0], linkJointTypes=[child_joint], linkJointAxis=[[0,0,1]], useMaximalCoordinates=maximal)
        child = 0
    else:
        b = p.createMultiBody(base_mass, -1, -1, [0,0,0.05], linkMasses=[0.01, child_mass], linkCollisionShapeIndices=[-1, dcol],
            linkVisualShapeIndices=[-1]*2, linkPositions=[[0,0,0],[0.06 if parent_joint==p.JOINT_REVOLUTE else 0,0,-0.02]], linkOrientations=[[0,0,0,1]]*2,
            linkInertialFramePositions=[[0,0,0]]*2, linkInertialFrameOrientations=[[0,0,0,1]]*2,
            linkParentIndices=[0,1], linkJointTypes=[parent_joint, child_joint],
            linkJointAxis=[[0,1,0] if parent_joint==p.JOINT_REVOLUTE else [0,0,1], [0,0,1]],
            useMaximalCoordinates=maximal)
        child = 1
        if not maximal:
            p.setJointMotorControl2(b, 0, p.VELOCITY_CONTROL, force=0)
    if inertia is not None:
        p.changeDynamics(b, child, localInertiaDiagonal=inertia)
    if filt == "pair":
        p.setCollisionFilterPair(floor, b, -1, child, 1)
    if filt == "groupmask":
        p.setCollisionFilterGroupMask(b, child, 1, 0xFFFF); p.setCollisionFilterGroupMask(floor, -1, 1, 0xFFFF)
    return floor, b, child

def urdf(merge):
    cid, floor = world()
    path = os.path.join(TMP, "fixed_child.urdf")
    open(path, "w").write("""<robot name="r">
 <link name="base"/>
 <link name="slider"><inertial><mass value="0.01"/><inertia ixx="1e-6" iyy="1e-6" izz="1e-6" ixy="0" ixz="0" iyz="0"/></inertial></link>
 <link name="pad"><inertial><mass value="0.001"/><inertia ixx="1e-8" iyy="1e-8" izz="1e-8" ixy="0" ixz="0" iyz="0"/></inertial>
  <collision><origin xyz="0 0 -0.02"/><geometry><box size="0.01 0.01 0.01"/></geometry></collision></link>
 <joint name="j0" type="prismatic"><parent link="base"/><child link="slider"/><axis xyz="0 0 1"/>
  <limit lower="-1" upper="1" effort="0" velocity="10"/></joint>
 <joint name="j1" type="fixed"><parent link="slider"/><child link="pad"/></joint>
</robot>""")
    flags = p.URDF_MERGE_FIXED_LINKS if merge else 0
    b = p.loadURDF(path, [0,0,0.05], useFixedBase=True, flags=flags)
    p.setJointMotorControl2(b, 0, p.VELOCITY_CONTROL, force=0)
    return floor, b, (0 if merge else 1)

cases = [
 ("基準: fixed 子リンク(質量 1 g)", dict()),
 ("質量: 子リンク 100 g", dict(child_mass=0.1)),
 ("質量: 子リンク 1 kg", dict(child_mass=1.0)),
 ("慣性: localInertiaDiagonal を大きく(1e-4)", dict(inertia=[1e-4]*3)),
 ("慣性: localInertiaDiagonal を小さく(1e-10)", dict(inertia=[1e-10]*3)),
 ("フィルタ: setCollisionFilterPair(enable=1)", dict(filt="pair")),
 ("フィルタ: setCollisionFilterGroupMask(全部 1)", dict(filt="groupmask")),
 ("作り方: base 質量あり(浮いた base)", dict(base_mass=0.01)),
 ("作り方: base に直接 fixed 子(固定 base)", dict(one_link=True)),
 ("作り方: base に直接 fixed 子(浮いた base)", dict(one_link=True, base_mass=0.01)),
 ("作り方: useMaximalCoordinates=True", dict(maximal=True)),
 ("対照: 子を prismatic(モーターなし・自由)", dict(child_joint=p.JOINT_PRISMATIC)),
]
for name, kw in cases:
    finish(name, *mb(**kw)[1:], ) if False else None
    floor, b, child = mb(**kw)
    finish(name, b, floor, child)
for merge in (False, True):
    floor, b, child = urdf(merge)
    finish(f"作り方: loadURDF(fixed){' + URDF_MERGE_FIXED_LINKS' if merge else ''}", b, floor, child)
