using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Net;
using System.Net.Sockets;
using System.Text;
using NUnit.Framework;
using UnityEngine;
using VRCast.Animations;
using VRCast.Tracking;

namespace VRCast.Tests
{
    public sealed class CanonicalAvatarTests
    {
        private const float Height = 1.7f;
        private static float HipY => Height * CanonicalAvatarRig.HipFraction;
        private GameObject _root;
        private Transform[] _bones;
        private Transform _helper;
        private CanonicalAvatarRig _rig;
        private static Vector3 V(float x,float y,float z) => new Vector3(x,y,z);

        [SetUp]
        public void BuildAPose()
        {
            _root = new GameObject("actor");
            _bones = new Transform[(int)HumanBodyBones.LastBone];
            Transform Bone(HumanBodyBones id,Transform parent,Vector3 p) {
                var t=new GameObject(id.ToString()).transform; t.SetParent(parent,false); t.localPosition=p;
                _bones[(int)id]=t; return t;
            }
            var hips=Bone(HumanBodyBones.Hips,_root.transform,V(0,HipY,0));
            var chest=Bone(HumanBodyBones.Chest,hips,V(0,.34f,0));
            Bone(HumanBodyBones.Head,chest,V(0,.3f,0));
            for (int side=0;side<2;side++)
            {
                bool l=side==0; int s=l?-1:1;
                var upper=Bone(l?HumanBodyBones.LeftUpperArm:HumanBodyBones.RightUpperArm,chest,V(.22f*s,.1f,0));
                upper.localRotation=Quaternion.AngleAxis(s*-35f,Vector3.forward)*Quaternion.AngleAxis(22f,Vector3.right);
                var helper=new GameObject("twist").transform;helper.SetParent(upper,false);
                helper.localRotation=Quaternion.AngleAxis(-22f,Vector3.right);
                if (l) _helper=helper;
                var lower=Bone(l?HumanBodyBones.LeftLowerArm:HumanBodyBones.RightLowerArm,helper,V(.28f*s,0,0));
                Bone(l?HumanBodyBones.LeftHand:HumanBodyBones.RightHand,lower,V(.23f*s,0,0));
                var leg=Bone(l?HumanBodyBones.LeftUpperLeg:HumanBodyBones.RightUpperLeg,hips,V(.1f*s,0,0));
                var shin=Bone(l?HumanBodyBones.LeftLowerLeg:HumanBodyBones.RightLowerLeg,leg,V(0,-HipY*.5f,0));
                Bone(l?HumanBodyBones.LeftFoot:HumanBodyBones.RightFoot,shin,V(0,-HipY*.5f,0));
            }
            _rig=new CanonicalAvatarRig(_root.transform,_bones);
        }
        [TearDown] public void RemoveAvatar() => UnityEngine.Object.DestroyImmediate(_root);

        private FbtFrame Frame(int n=1)
        {
            var j=new List<FbtJoint>();
            for (int i=0;i<_bones.Length;i++) if (_bones[i]!=null)
                j.Add(new FbtJoint { Role=CanonicalAvatarRig.Roles[i], Rotation=Quaternion.identity,
                    Position=_bones[i].position, Confidence=1 });
            return new FbtFrame{FrameId=n,TimestampNs=(n-1)*40000000L,TrackId=7,SkeletonOk=true,
                PersonHeight=Height,Joints=j.ToArray()};
        }
        private static void Set(FbtFrame f,string role,Quaternion? rotation=null,Vector3? p=null,bool? inferred=null)
        {
            int i=Array.FindIndex(f.Joints,j=>j.Role==role);
            var j=f.Joints[i];
            if(rotation.HasValue) j.Rotation=rotation.Value;
            if(p.HasValue) j.Position=p.Value;
            if(inferred.HasValue) j.Inferred=inferred.Value;
            f.Joints[i]=j;
        }
        private CanonicalAvatarRig.SampledAvatar Sample(FbtFrame f,bool mirror=false,bool stand=true)
        {
            var s=new CanonicalAvatarRig.SampledAvatar();
            _rig.Sample(f,mirror,stand,f.PersonHeight,HumanOrigin.Default(f.PersonHeight,f.FloorY),s);
            return s;
        }
        private void Apply(CanonicalAvatarRig.SampledAvatar s)
        {
            foreach(int i in _rig.Order) if(s.Drive[i]) _bones[i].localRotation=s.Local[i];
            _bones[(int)HumanBodyBones.Hips].localPosition=_rig.RestHips+_rig.LocalOffset(s.HipsOffset);
        }
        private Vector3 Direction(HumanBodyBones a,HumanBodyBones b) =>
            _root.transform.InverseTransformDirection(_bones[(int)b].position-_bones[(int)a].position).normalized;

        [Test]
        public void RotatedAPoseBindAndTwistHelpersReachCanonicalTWithoutTranslatingLimbs()
        {
            var old=_bones[(int)HumanBodyBones.LeftLowerArm].localPosition;
            var f=Frame(); _root.transform.rotation=Quaternion.Euler(0,65,0);
            _helper.localRotation=Quaternion.Euler(20,13,-22);
            var target=Sample(f); Apply(target);
            Assert.Less(Vector3.Angle(Direction(HumanBodyBones.LeftLowerArm,HumanBodyBones.LeftHand),Vector3.left),.08f);
            Assert.Less(Vector3.Angle(Direction(HumanBodyBones.RightUpperArm,HumanBodyBones.RightLowerArm),Vector3.right),.08f);
            Assert.AreEqual(old,_bones[(int)HumanBodyBones.LeftLowerArm].localPosition);
        }

        [Test]
        public void RootMotionIsNotRecenteredPerFrameAndCrouchingDoesNotScaleAvatar()
        {
            var f=Frame(); Set(f,"hips",p:V(.3f,HipY-.32f,.21f)); var sample=Sample(f);
            Assert.Less((sample.HipsOffset-V(.3f,-.32f,.21f)).magnitude,.0001f);
            Apply(sample); Assert.AreEqual(Vector3.one,_root.transform.localScale);
            var o=new HumanOrigin(V(.3f,HipY,.21f),90);
            Assert.Less(o.Offset(V(.3f,HipY-.2f,.21f),false).x,.00001f);
            Assert.That(o.Offset(V(.3f,HipY-.2f,.21f),false).y,Is.EqualTo(-.2f).Within(.0001f));
        }

        [Test]
        public void GlobalDeltaMovesTheCorrectLimbAndMirrorSwapsAnatomicalSource()
        {
            var f=Frame();var turn=Quaternion.AngleAxis(-90f,Vector3.forward);
            Set(f,"left_upper_arm",turn); Set(f,"left_lower_arm",turn); Set(f,"left_hand",turn);
            // Deliberately impossible source positions. Avatar poses are rotation-only.
            Set(f,"left_lower_arm",p:V(22,63,-42));
            Apply(Sample(f,true));
            Assert.Less(Vector3.Angle(Direction(HumanBodyBones.RightUpperArm,HumanBodyBones.RightLowerArm),Vector3.up),.08f);
            Assert.Less(Vector3.Angle(Direction(HumanBodyBones.LeftUpperArm,HumanBodyBones.LeftLowerArm),Vector3.left),.08f);
        }

        [Test]
        public void MissingOneLegCanReturnToIdleWithoutDroppingTheOtherOrArms()
        {
            var f=Frame();
            foreach(var k in new[]{"left_upper_leg","left_lower_leg","left_foot"})Set(f,k,Quaternion.Euler(40,15,0),inferred:true);
            var off=Sample(f,false,false);
            Assert.IsFalse(off.Drive[(int)HumanBodyBones.LeftUpperLeg]);
            Assert.IsTrue(off.Drive[(int)HumanBodyBones.RightUpperLeg]);
            Assert.IsTrue(off.Drive[(int)HumanBodyBones.LeftHand]);
            var on=Sample(f); Apply(on);
            Assert.IsTrue(on.Drive[(int)HumanBodyBones.LeftUpperLeg]);
            Assert.Less(Vector3.Angle(Direction(HumanBodyBones.LeftUpperLeg,HumanBodyBones.LeftLowerLeg),Vector3.down),.08f);
        }

        [Test]
        public void DisproportionateAvatarKeepsEncodedAnkleWithoutChangingEitherBoneLength()
        {
            int lu=(int)HumanBodyBones.LeftUpperLeg, ll=(int)HumanBodyBones.LeftLowerLeg, lf=(int)HumanBodyBones.LeftFoot;
            _bones[ll].localPosition=Vector3.down*HipY*.67f;
            _bones[lf].localPosition=Vector3.down*HipY*.33f;
            _rig=new CanonicalAvatarRig(_root.transform,_bones);
            var f=Frame(); var target=V(-.1f,0,0);
            for (int i=0;i<=10;i++)
            {
                Vector3 pelvis=V(i*.003f,HipY-.07f-.015f*i,0), hip=pelvis+Vector3.left*.1f;
                Vector3 axis=(target-hip).normalized;float distance=(target-hip).magnitude;
                float length=HipY*.5f;Vector3 pole=Vector3.ProjectOnPlane(Vector3.forward,axis).normalized;
                Vector3 knee=hip+axis*(distance*.5f)+pole*Mathf.Sqrt(length*length-distance*distance*.25f);
                f.FrameId=i+1;f.TimestampNs=i*33000000L;
                Set(f,"hips",p:pelvis);
                Set(f,"left_upper_leg",Quaternion.FromToRotation(Vector3.down,knee-hip),p:hip);
                Set(f,"left_lower_leg",Quaternion.FromToRotation(Vector3.down,target-knee),p:knee);
                Set(f,"left_foot",Quaternion.identity,p:target);
                Apply(Sample(f));
                Assert.Less((_bones[lf].position-target).magnitude,.0004f);
                Assert.That((_bones[lu].position-_bones[ll].position).magnitude,Is.EqualTo(HipY*.67f).Within(.0001f));
                Assert.That((_bones[ll].position-_bones[lf].position).magnitude,Is.EqualTo(HipY*.33f).Within(.0001f));
            }
            for(int i=0;i<f.Joints.Length;i++) f.Joints[i].Inferred=true;
            Apply(Sample(f)); Assert.Less((_bones[lf].position-target).magnitude,.0004f,"short all-inferred hold must retain the same display pose");
        }

        [Test]
        public void CalibrationUsesObservedAnatomicalAnchorsNotTheReconstructedPelvis()
        {
            var f=Frame();Set(f,"hips",inferred:true);
            Assert.IsTrue(HumanOrigin.TryCalibrate(f,out var o));
            Assert.That(o.Offset(new Vector3(0,HipY,0),false).magnitude,Is.LessThan(.0001f));
            for (int i=0;i<f.Joints.Length;i++) f.Joints[i].Inferred=true;
            Assert.IsFalse(HumanOrigin.TryCalibrate(f,out _));
        }

        [Test]
        public void V5OnlyFiniteRotationsAndStrictlyIncreasingCaptureTime()
        {
            const string json="{\"version\":5,\"frame_id\":1,\"timestamp_ns\":\"12\",\"track_id\":3,\"skeleton_ok\":true,\"person_height\":1.7,\"joints\":[{\"role\":\"hips\",\"position\":[0,1,0],\"rotation\":[0,0,0,1],\"tracking_state\":\"inferred\",\"confidence\":0},{\"role\":\"left_hand\",\"position\":[0,0,0],\"rotation\":[0,0,0,0],\"tracking_state\":\"observed\"}]}";
            Assert.IsFalse(FbtPacket.TryParseFrame(json.Replace("\"version\":5","\"version\":1"),out _));
            Assert.IsTrue(FbtPacket.TryParseFrame(json,out var f)); Assert.IsTrue(f.SkeletonOk);
            Assert.AreEqual(1,f.Joints.Length); Assert.IsTrue(f.Joints[0].Inferred);
            var b=new FbtPoseBuffer(); Assert.IsTrue(b.Push(f)); Assert.IsFalse(b.Push(f));
            var older=Frame(3);older.TimestampNs=11;Assert.IsFalse(b.Push(older));
            b.Clear();Assert.IsTrue(b.Push(older));
            Assert.IsTrue(FbtPacket.TryParseStatus("STATUS: {\"version\":5,\"detect_fps\":12}",out var status));
            Assert.AreEqual(12,status.detect_fps);
            Assert.IsTrue(FbtPacket.TryParseInstallProgress("2/3 Pose model 42%",out var progress));
            Assert.That(progress.ItemFraction,Is.EqualTo(.42f).Within(.0001f));
        }

        [Test]
        public void GeneratedClipHasNativeRotationAndPositionCurvesAndRoundTripsThroughPreview()
        {
            var first=Frame();var second=Frame(2); second.TimestampNs=167_000_000;
            Set(second,"hips",p:V(.24f,HipY-.12f,.09f));Set(second,"right_lower_arm",Quaternion.Euler(25,15,12));
            var sample=Sample(second);string path=Path.GetTempFileName();
            try
            {
                FbtAnimationClipExporter.ExportBound(path,_rig,new[]{first,second},true,false);
                string yaml=File.ReadAllText(path);
                StringAssert.Contains("m_RotationCurves:\n  - curve:",yaml.Replace("\r",""));
                StringAssert.Contains("m_PositionCurves:\n  - curve:",yaml.Replace("\r",""));
                Assert.IsTrue(BodyAnimationClip.TryLoad(path,out var clip,out var err),err.ToString());
                Assert.That(clip.Length,Is.EqualTo(.167f).Within(.0001f));
                var hips=clip.Tracks.Single(x=>x.Path=="Hips");
                Assert.Less((hips.SamplePosition(clip.Length,Vector3.zero)-(V(.24f,HipY-.12f,.09f))).magnitude,.001f);
                var arm=clip.Tracks.Single(x=>x.Path.EndsWith("/RightLowerArm",StringComparison.Ordinal));
                Assert.Less(Quaternion.Angle(arm.SampleRotation(clip.Length),sample.Local[(int)HumanBodyBones.RightLowerArm]),.1f);
            }
            finally { File.Delete(path); }
        }

        [Test]
        public void AvatarIndependentOscPreservesRootInLoopbackPacketAndOmitsUnobservedFoot()
        {
            var f=Frame();Set(f,"hips",p:V(.33f,HipY-.2f,.41f));Set(f,"left_foot",inferred:true);
            VerifyOsc(f);
        }

        private static void VerifyOsc(FbtFrame f)
        {
            using var peer=new UdpClient(new IPEndPoint(IPAddress.Loopback,0));
            using var sender=new FbtOscSender();
            var ep=(IPEndPoint)peer.Client.LocalEndPoint;
            peer.Client.ReceiveTimeout=1500;
            sender.Ensure("127.0.0.1",ep.Port);sender.SendBody(f,HumanOrigin.Default(f.PersonHeight,f.FloorY),false);
            var expected = FbtOscSender.Slots.Where(s => f.TryJoint(s.Role,out var j) && (!j.Inferred || s.Role=="hips" || s.Role=="chest")).ToArray();
            var messages=new Dictionary<string,Vector3>();
            for(int i=0;i<expected.Length*2;i++)
            {
                var remote=new IPEndPoint(IPAddress.Any,0);byte[] bytes=peer.Receive(ref remote);
                int end=Array.IndexOf(bytes,(byte)0);string address=Encoding.ASCII.GetString(bytes,0,end);
                int tags=(end+4)&~3;Assert.AreEqual(",fff",Encoding.ASCII.GetString(bytes,tags,4));
                float Read(int offset) { byte[] piece=new byte[4];Buffer.BlockCopy(bytes,bytes.Length-12+offset,piece,0,4);
                    if(BitConverter.IsLittleEndian) Array.Reverse(piece);return BitConverter.ToSingle(piece,0); }
                messages[address]=new Vector3(Read(0),Read(4),Read(8));
            }
            foreach(var s in expected) {
                Assert.IsTrue(f.TryJoint(s.Role,out var j)); Assert.Less((messages["/tracking/trackers/"+s.Slot+"/position"]-j.Position).magnitude,.0001f);
            }
            if (f.TryJoint("left_foot",out var lf)&&lf.Inferred) Assert.IsFalse(messages.ContainsKey("/tracking/trackers/3/position"));
        }

        [Test]
        public void RenderInterpolationDoesNotInventDriftAndReleasesToIdleAfterLoss()
        {
            var playback=new CanonicalAvatarPlayback(_rig);var f=Frame();
            Set(f,"hips",p:V(.28f,HipY-.12f,0));
            var pose=Sample(f);
            const float dt=1f/120;
            for(int i=0;i<60;i++) {
                playback.Restore(); if(i%4==0){ f.FrameId++; f.TimestampNs+=33333333L; }
                playback.Present(f,i*dt,dt,true,false,true,0,HumanOrigin.Default(Height,0));
                if(i>=20) Assert.Less((_bones[(int)HumanBodyBones.Hips].localPosition-(_rig.RestHips+pose.HipsOffset)).magnitude,.0001f);
            }
            Assert.IsTrue(playback.IsTracking);
            for(int i=60;i<90;i++){ playback.Restore();playback.Present(null,i*dt,dt,true,false,true,0,default); }
            Assert.IsFalse(playback.IsTracking);
            Assert.Less((_bones[(int)HumanBodyBones.Hips].localPosition-_rig.RestHips).magnitude,.0001f);
        }

        [TestCase(.5f)]
        [TestCase(.67f)]
        public void RealCaptureDrives120HzPlaybackWithoutStretchAndReportsContacts(float femurFraction)
        {
            foreach(var leg in new[] { HumanBodyBones.LeftLowerLeg, HumanBodyBones.RightLowerLeg })
                _bones[(int)leg].localPosition=Vector3.down*(HipY*femurFraction);
            foreach(var foot in new[] { HumanBodyBones.LeftFoot, HumanBodyBones.RightFoot })
                _bones[(int)foot].localPosition=Vector3.down*(HipY*(1-femurFraction));
            _rig=new CanonicalAvatarRig(_root.transform,_bones);
            string input=Environment.GetEnvironmentVariable("VRCAST_FBT_EVIDENCE_JSONL");
            if(string.IsNullOrEmpty(input)) Assert.Ignore("Set VRCAST_FBT_EVIDENCE_JSONL to a local v5 recording.");
            var fs=new List<FbtFrame>();
            foreach (var line in File.ReadLines(input)) {
                Assert.IsTrue(FbtPacket.TryParseFrame(line,out var f));fs.Add(f);
            }
            Assert.Greater(fs.Count,1);
            var live=new CanonicalAvatarPlayback(_rig);
            var ankle=new[]{HumanBodyBones.LeftFoot,HumanBodyBones.RightFoot};
            var knee=new[]{HumanBodyBones.LeftLowerLeg,HumanBodyBones.RightLowerLeg};
            var previous=new Vector3[2];var prevHuman=new Vector3[2];var contacts=new bool[2];
            var lengths=ankle.Select((b,i)=>(_bones[(int)b].position-_bones[(int)knee[i]].position).magnitude).ToArray();
            var steps=new List<float>();var humanSteps=new List<float>();
            float stretch=0f; int iFrame=0,rendered=0;
            const float dt=1f/120;
            int limit=(int)((fs[fs.Count-1].TimestampNs-fs[0].TimestampNs)*1e-9/dt)+22;
            for(int tick=0;tick<limit;tick++) {
                float now=tick*dt;
                while(iFrame+1<fs.Count && (fs[iFrame+1].TimestampNs-fs[0].TimestampNs)*1e-9 <= now) ++iFrame;
                var f=fs[iFrame];live.Restore();
                live.Present(f,now,dt,true,false,true,0,HumanOrigin.Default(f.PersonHeight,f.FloorY));
                rendered++;
                for(int j=0;j<2;j++) stretch=Math.Max(stretch,Math.Abs((_bones[(int)ankle[j]].position-_bones[(int)knee[j]].position).magnitude-lengths[j]));
                // At each settled display endpoint compare like-for-like with the same
                // canonical frame. Contact displacement is horizontal, per captured sample.
                float arrived=(f.TimestampNs-fs[0].TimestampNs)*1e-9f;
                if(now >= arrived+.065f && now < arrived+.065f+dt) {
                    for(int j=0;j<2;j++){
                        string role=j==0?"left_foot":"right_foot";
                        bool current=j==0?f.LeftFootContact:f.RightFootContact;
                        if(!f.TryJoint(role,out var fj)){contacts[j]=false;continue;}
                        Vector3 real=_bones[(int)ankle[j]].position;
                        if(current && contacts[j]) {
                            var a=real-previous[j];a.y=0;var b=fj.Position-prevHuman[j];b.y=0;
                            steps.Add(a.magnitude);humanSteps.Add(b.magnitude);
                        }
                        contacts[j]=current;previous[j]=real;prevHuman[j]=fj.Position;
                    }
                }
            }
            Assert.Less(stretch,.0001f);Assert.Greater(rendered,fs.Count);Assert.IsTrue(live.IsTracking);
            string P95(List<float> v){v.Sort();return v.Count==0?"n/a":(v[(int)((v.Count-1)*.95f)]*1000f).ToString("0.00");}
            TestContext.WriteLine("femurFraction="+femurFraction+" draws="+rendered+" maxShinLengthErrorMm="+(stretch*1000f)+" supportedPairs="+steps.Count
                +" horizontalStepP95mm avatar="+P95(steps)+" human="+P95(humanSteps));
        }

#if UNITY_EDITOR
        [Test]
        public void UnityImporterSamplesGeneratedClipOnItsTargetHierarchy()
        {
            var f=Frame();var g=Frame(2);Set(g,"hips",p:V(.22f,HipY-.1f,.07f));
            string projectPath="Assets/__vrcast_fbt_test_"+Guid.NewGuid().ToString("N")+".anim";
            try {
                FbtAnimationClipExporter.ExportBound(projectPath,_rig,new[]{f,g},true,false);
                UnityEditor.AssetDatabase.ImportAsset(projectPath,UnityEditor.ImportAssetOptions.ForceSynchronousImport);
                var clip=UnityEditor.AssetDatabase.LoadAssetAtPath<AnimationClip>(projectPath);
                Assert.IsNotNull(clip);
                Assert.Greater(UnityEditor.AnimationUtility.GetCurveBindings(clip).Length,0);
                clip.SampleAnimation(_root,clip.length);
                Assert.Less((_bones[(int)HumanBodyBones.Hips].localPosition-V(.22f,HipY-.1f,.07f)).magnitude,.001f);
            }
            finally { if(!UnityEditor.AssetDatabase.DeleteAsset(projectPath) && File.Exists(projectPath)) File.Delete(projectPath); }
        }
#endif

        // Replay an actual detector+pose recording without checking private images, avatars
        // or model weights into source control. Use the normal Full Body tab for camera capture.
        [Test]
        public void RecordedObservationStreamFeedsRetargetOscAndClipPreview()
        {
            string input=Environment.GetEnvironmentVariable("VRCAST_FBT_EVIDENCE_JSONL");
            if(string.IsNullOrEmpty(input)) Assert.Ignore("Set VRCAST_FBT_EVIDENCE_JSONL to a local v5 recording.");
            var frames=new List<FbtFrame>();
            foreach (var line in File.ReadLines(input)) {
                Assert.IsTrue(FbtPacket.TryParseFrame(line,out var frame));frames.Add(frame);
            }
            var first=frames.First(f=>f.SkeletonOk); var last=frames.Last(f=>f.SkeletonOk);
            Assert.IsTrue(HumanOrigin.TryCalibrate(first,out _),"measured hip/shoulder anchors support the reconstructed root");
            var before=Sample(first); var after=Sample(last); Apply(after);
            foreach(int i in _rig.Order) if(after.Drive[i]) Assert.IsFalse(float.IsNaN(_bones[i].rotation.w));
            string path=Path.GetTempFileName();
            try {
                FbtAnimationClipExporter.ExportBound(path,_rig,frames,true,false);
                Assert.IsTrue(BodyAnimationClip.TryLoad(path,out var clip,out var err),err.ToString());
                var hips=clip.Tracks.First(t=>t.Path=="Hips");
                Assert.Less((hips.SamplePosition(clip.Length,Vector3.zero)-(_rig.RestHips+_rig.LocalOffset(after.HipsOffset))).magnitude,.001f);
                for(int i=0;i<_bones.Length;i++) if(after.Drive[i]) {
                    var t=clip.Tracks.First(track=>track.Path.Split('/').Last()==_bones[i].name);
                    Assert.Less(Quaternion.Angle(t.SampleRotation(clip.Length),after.Local[i]),.1f);
                }
                VerifyOsc(first);
                TestContext.WriteLine("v5 frames="+frames.Count+" valid="+frames.Count(f=>f.SkeletonOk)
                    +" tracks="+clip.Tracks.Count+" duration="+clip.Length+" clipBytes="+new FileInfo(path).Length
                    +" rootTravelM="+(after.HipsOffset-before.HipsOffset).magnitude);
            } finally { File.Delete(path); }
        }
    }
}
