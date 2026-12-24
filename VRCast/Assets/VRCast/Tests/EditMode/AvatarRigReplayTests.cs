using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using NUnit.Framework;
using UnityEngine;
using VRCast.Animations;
using VRCast.Tracking;

namespace VRCast.Tests
{
    /// <summary>Private, optional numerical evaluation on an actual licensed avatar hierarchy.
    /// Only reads the glTF JSON chunk: never loads textures, meshes or external URIs.
    /// This measures retargeted transforms, not the appearance of the skinned mesh.</summary>
    public sealed class AvatarRigReplayTests
    {
#pragma warning disable 0649
        [Serializable] private class Glb { public Node[] nodes; public Extensions extensions; }
        [Serializable] private class Node { public string name; public int[] children; public float[] translation,rotation,scale,matrix; }
        [Serializable] private class Extensions { public Vrm VRM; }
        [Serializable] private class Vrm { public Humanoid humanoid; }
        [Serializable] private class Humanoid { public Map[] humanBones; }
        [Serializable] private class Map { public string bone; public int node; }
#pragma warning restore 0649
        [Test]
        public void LocalVrm0HierarchyAndRealDetectionDriveConsistentAvatarAndClip()
        {
            string model=Environment.GetEnvironmentVariable("VRCAST_FBT_AVATAR_VRM0");
            string poses=Environment.GetEnvironmentVariable("VRCAST_FBT_EVIDENCE_JSONL");
            if(string.IsNullOrEmpty(model)||string.IsNullOrEmpty(poses))
                Assert.Ignore("Set VRCAST_FBT_AVATAR_VRM0 (local licensed VRM 0.x) and VRCAST_FBT_EVIDENCE_JSONL.");
            Glb data;
            using(var read=new BinaryReader(File.OpenRead(model),Encoding.UTF8))
            {
                Assert.AreEqual(0x46546C67u,read.ReadUInt32());Assert.AreEqual(2u,read.ReadUInt32());
                uint size=read.ReadUInt32(),chunk=read.ReadUInt32();Assert.AreEqual(0x4E4F534Au,read.ReadUInt32());
                Assert.LessOrEqual(chunk,32u*1024*1024);Assert.LessOrEqual((long)chunk+20,read.BaseStream.Length);
                Assert.LessOrEqual((long)size,read.BaseStream.Length);
                data=JsonUtility.FromJson<Glb>(Encoding.UTF8.GetString(read.ReadBytes((int)chunk)).TrimEnd('\0',' '));
            }
            Assert.IsNotNull(data?.extensions?.VRM?.humanoid?.humanBones);
            Assert.LessOrEqual(data.nodes.Length,65536);
            var root=new GameObject("AvatarReplay");
            string clipPath=Path.GetTempFileName();
            var nodes=new Transform[data.nodes.Length];
            try
            {
                for(int i=0;i<nodes.Length;i++) {
                    var n=data.nodes[i];if(n.matrix!=null && n.matrix.Length!=0) Assert.Ignore("This structural fixture reader expects local TRS.");
                    var t=new GameObject(n.name??("node"+i)).transform;nodes[i]=t;t.SetParent(root.transform,false);
                    if(n.translation?.Length==3) t.localPosition=new Vector3(n.translation[0],n.translation[1],-n.translation[2]);
                    if(n.rotation?.Length==4) t.localRotation=new Quaternion(-n.rotation[0],-n.rotation[1],n.rotation[2],n.rotation[3]);
                    if(n.scale?.Length==3) t.localScale=new Vector3(n.scale[0],n.scale[1],n.scale[2]);
                }
                for(int i=0;i<nodes.Length;i++) if(data.nodes[i].children!=null)
                    foreach(int c in data.nodes[i].children) {Assert.That(c,Is.InRange(0,nodes.Length-1));nodes[c].SetParent(nodes[i],false);}
                var bones=new Transform[(int)HumanBodyBones.LastBone];
                foreach(var entry in data.extensions.VRM.humanoid.humanBones)
                    if(Enum.TryParse(entry.bone,true,out HumanBodyBones b) && b!=HumanBodyBones.LastBone && !HumanoidRetarget.IsExcluded((int)b))
                        bones[(int)b]=nodes[entry.node];
                var rig=new CanonicalAvatarRig(root.transform,bones);
                var fs=new List<FbtFrame>();
                foreach(var line in File.ReadLines(poses)) {Assert.IsTrue(FbtPacket.TryParseFrame(line,out var frame));fs.Add(frame);}
                Assert.Greater(fs.Count,0);var playback=new CanonicalAvatarPlayback(rig);
                float elapsed=0;int current=0,rendered=0;
                float end=(fs.Last().TimestampNs-fs[0].TimestampNs)*1e-9f;
                while(elapsed<=end+.24f) {
                    while(current+1<fs.Count && (fs[current+1].TimestampNs-fs[0].TimestampNs)*1e-9<=elapsed)current++;
                    playback.Restore();var f=fs[current];playback.Present(f,elapsed,1f/120f,true,false,true,0,HumanOrigin.Default(f.PersonHeight,f.FloorY));
                    elapsed+=1f/120f;rendered++;
                }
                Assert.IsTrue(fs.Last().SkeletonOk,"Use a clip that ends while tracking to compare endpoints.");
                var actualPose=rig.Order.ToDictionary(id=>id,id=>bones[id].localRotation);
                var actualHips=bones[(int)HumanBodyBones.Hips].localPosition;
                playback.Restore();
                FbtAnimationClipExporter.ExportBound(clipPath,rig,fs,true,false);
                Assert.IsTrue(BodyAnimationClip.TryLoad(clipPath,out var clip,out var err),err.ToString());
                var paths=new Dictionary<string,int>();
                foreach(int i in rig.Order) {
                    var names=new List<string>();for(var n=bones[i];n!=root.transform;n=n.parent)names.Add(n.name);
                    names.Reverse();paths[string.Join("/",names)]=i;
                }
                float maxDeg=0f,rootDistance=0f;
                foreach(var track in clip.Tracks) {
                    Assert.IsTrue(paths.TryGetValue(track.Path,out int id));
                    if(track.HasRotation) maxDeg=Mathf.Max(maxDeg,Quaternion.Angle(track.SampleRotation(clip.Length),actualPose[id]));
                    if(track.HasPosition) rootDistance=(track.SamplePosition(clip.Length,Vector3.zero)-actualHips).magnitude;
                }
                Assert.Less(maxDeg,.11f);Assert.Less(rootDistance,.0002f);Assert.Greater(clip.Tracks.Count,10);
                TestContext.WriteLine("avatar nodes="+nodes.Length+" mapped="+rig.Order.Length+" frames="+fs.Count+" draws="+rendered+
                    " outputTracks="+clip.Tracks.Count+" maxLiveClipRotationDeg="+maxDeg+" pelvisDeltaMm="+(rootDistance*1000f));
            }
            finally { UnityEngine.Object.DestroyImmediate(root);File.Delete(clipPath); }
        }
    }
}
