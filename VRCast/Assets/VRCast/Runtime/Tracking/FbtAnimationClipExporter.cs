using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Text;
using UnityEngine;

namespace VRCast.Tracking
{
    /// <summary>Offline and live bind exactly the same canonical rotation to the same avatar.
    /// The offline solver already used future observations; do not smooth the output again.</summary>
    public static class FbtAnimationClipExporter
    {
        public static void Export(string path, Animator animator, IEnumerable<FbtFrame> frames,
            bool standWhenFeetHidden, bool bodyMirror)
        {
            var rig = CanonicalAvatarRig.From(animator);
            if (rig == null) throw new InvalidOperationException("A Humanoid avatar with Hips is required.");
            ExportBound(path, rig, frames, standWhenFeetHidden, bodyMirror);
        }

        internal static void ExportBound(string path, CanonicalAvatarRig rig, IEnumerable<FbtFrame> frames,
            bool standWhenFeetHidden, bool bodyMirror)
        {
            if (frames == null) throw new InvalidOperationException("Empty pose stream.");
            var keys = new List<Key>();
            var active = new bool[rig.Bones.Length];
            var sample = new CanonicalAvatarRig.SampledAvatar();
            long start = -1, stamp = -1;
            Key lastValid = null;
            int oldTrack = -1;
            foreach (var frame in frames)
            {
                if (frame == null || frame.TimestampNs <= stamp) continue;
                stamp = frame.TimestampNs;
                if (start < 0) start = stamp;
                float t = (stamp - start) * 1e-9f;
                if (keys.Count > 0 && t <= keys[keys.Count-1].Time) continue;
                rig.Sample(frame, bodyMirror, standWhenFeetHidden, frame.PersonHeight,
                    HumanOrigin.Default(frame.PersonHeight, frame.FloorY), sample, false);
                var key = new Key { Time = t, R = (Quaternion[])sample.Local.Clone(),
                    P = rig.RestHips + rig.LocalOffset(sample.HipsOffset) };
                if (frame.SkeletonOk)
                {
                    foreach (int i in rig.Order) active[i] |= sample.Drive[i];
                    // A match to a different actor is a cut, not an impossibly fast step.
                    if (oldTrack >= 0 && oldTrack != frame.TrackId && keys.Count > 0)
                    {
                        var p = keys[keys.Count-1];
                        float before = t - Mathf.Min(.0001f, (t - p.Time)*.5f);
                        if (before > p.Time && before < t) keys.Add(new Key { Time=before, P=p.P, R=p.R });
                    }
                    oldTrack = frame.TrackId; lastValid = key;
                }
                else if (lastValid != null)
                {
                    float release = Mathf.Clamp01((t - lastValid.Time) / .15f);
                    foreach (int i in rig.Order) key.R[i] = Quaternion.Slerp(lastValid.R[i],key.R[i],release);
                    key.P = Vector3.Lerp(lastValid.P,key.P,release);
                }
                if (keys.Count > 0)
                {
                    var previous = keys[keys.Count-1].R;
                    foreach (int i in rig.Order)
                    {
                        var q = key.R[i]; var p = previous[i];
                        if (p.x*q.x + p.y*q.y + p.z*q.z + p.w*q.w < 0)
                            key.R[i] = new Quaternion(-q.x,-q.y,-q.z,-q.w);
                    }
                }
                keys.Add(key);
            }
            if (lastValid == null) throw new InvalidOperationException("The video did not contain a valid body pose.");
            // Replacing an existing clip must not truncate it on an export/storage failure.
            string temp = Path.Combine(Path.GetDirectoryName(Path.GetFullPath(path)), "." + Guid.NewGuid().ToString("N") + ".anim.tmp");
            try
            {
                WriteClip(temp, Path.GetFileNameWithoutExtension(path), rig, keys, active);
                if (File.Exists(path)) File.Replace(temp,path,null);
                else File.Move(temp,path);
            }
            finally { if (File.Exists(temp)) File.Delete(temp); }
        }

        private sealed class Key { public float Time; public Vector3 P; public Quaternion[] R; }
        private static string F(float x) => x.ToString("R",CultureInfo.InvariantCulture);
        private static string Quote(string s) => "\"" + s.Replace("\\","\\\\").Replace("\"","\\\"").Replace("\n","\\n").Replace("\r","\\r") + "\"";
        private static string PathFor(Transform root, Transform node)
        {
            var parts = new List<string>();
            for (; node != null && node != root; node = node.parent) parts.Add(node.name);
            parts.Reverse(); return string.Join("/",parts);
        }
        private static float Get(Key k, int bone, int c)
        {
            if (bone < 0) return c == 0 ? k.P.x : c == 1 ? k.P.y : k.P.z;
            var q = k.R[bone]; return c == 0 ? q.x : c == 1 ? q.y : c == 2 ? q.z : q.w;
        }

        // Native transform curves are used by Unity. Component editor curves make
        // the very same keys editable and readable by VRCast's text clip preview.
        private static void WriteClip(string path,string clipName, CanonicalAvatarRig rig, List<Key> keys, bool[] active)
        {
            using var w = new StreamWriter(path,false,new UTF8Encoding(false));
            w.WriteLine("%YAML 1.1\n%TAG !u! tag:unity3d.com,2011:\n--- !u!74 &7400000\nAnimationClip:");
            w.WriteLine("  m_ObjectHideFlags: 0\n  m_CorrespondingSourceObject: {fileID: 0}\n  m_PrefabInstance: {fileID: 0}\n  m_PrefabAsset: {fileID: 0}");
            w.WriteLine("  m_Name: " + Quote(clipName));
            w.WriteLine("  serializedVersion: 7\n  m_Legacy: 0\n  m_Compressed: 0\n  m_UseHighQualityCurve: 1\n  m_RotationCurves:");
            int hip = (int)HumanBodyBones.Hips;
            foreach (int i in rig.Order) if (active[i]) Curve(w,keys,i,-1,PathFor(rig.Root,rig.Bones[i]));
            string hipsPath = PathFor(rig.Root,rig.Bones[hip]);
            w.WriteLine("  m_CompressedRotationCurves: []\n  m_EulerCurves: []\n  m_PositionCurves:");
            Curve(w,keys,-1,-1,hipsPath);
            w.WriteLine("  m_ScaleCurves: []\n  m_FloatCurves: []\n  m_PPtrCurves: []\n  m_SampleRate: 30\n  m_WrapMode: 0");
            w.WriteLine("  m_Bounds:\n    m_Center: {x: 0, y: 0, z: 0}\n    m_Extent: {x: 0, y: 0, z: 0}\n  m_ClipBindingConstant:\n    genericBindings:");
            void Binding(string bindingPath,int attribute)
            {
                // Native Transform binding ids: local position 1, quaternion 2.
                uint hash=unchecked((uint)Animator.StringToHash(bindingPath));
                w.WriteLine("    - serializedVersion: 2\n      path: "+hash.ToString(CultureInfo.InvariantCulture)
                    +"\n      attribute: "+attribute+"\n      script: {fileID: 0}\n      typeID: 4\n      customType: 0\n      isPPtrCurve: 0\n      isIntCurve: 0\n      isSerializeReferenceCurve: 0");
            }
            foreach(int i in rig.Order) if(active[i]) Binding(PathFor(rig.Root,rig.Bones[i]),2);
            Binding(hipsPath,1);
            w.WriteLine("    pptrCurveMapping: []");
            w.WriteLine("  m_AnimationClipSettings:\n    serializedVersion: 2\n    m_AdditiveReferencePoseClip: {fileID: 0}\n    m_AdditiveReferencePoseTime: 0\n    m_StartTime: 0");
            w.WriteLine("    m_StopTime: " + F(keys[keys.Count-1].Time));
            w.WriteLine("    m_OrientationOffsetY: 0\n    m_Level: 0\n    m_CycleOffset: 0\n    m_LoopTime: 0\n    m_LoopBlend: 0\n    m_LoopBlendOrientation: 0\n    m_LoopBlendPositionY: 0\n    m_LoopBlendPositionXZ: 0\n    m_KeepOriginalOrientation: 0\n    m_KeepOriginalPositionY: 1\n    m_KeepOriginalPositionXZ: 0\n    m_HeightFromFeet: 0\n    m_Mirror: 0\n  m_EditorCurves:");
            foreach (int i in rig.Order) if (active[i])
                for (int c=0;c<4;c++) Curve(w,keys,i,c,PathFor(rig.Root,rig.Bones[i]));
            for (int c=0;c<3;c++) Curve(w,keys,-1,c,hipsPath);
            w.WriteLine("  m_EulerEditorCurves: []\n  m_HasGenericRootTransform: 0\n  m_HasMotionFloatCurves: 0\n  m_Events: []");
        }
        private static void Curve(TextWriter w, List<Key> keys, int bone, int component, string path)
        {
            bool scalar = component >= 0;
            int dims = bone < 0 ? 3 : 4;
            string Format(int index,int other, bool slope)
            {
                float Val(int c) {
                    float v = Get(keys[index],bone,c);
                    if (!slope || other == index) return slope ? 0f : v;
                    return (Get(keys[other],bone,c) - v) / (keys[other].Time - keys[index].Time);
                }
                if (scalar) return F(Val(component));
                return "{x: " + F(Val(0)) + ", y: " + F(Val(1)) + ", z: " + F(Val(2))
                    + (dims==4 ? ", w: " + F(Val(3)) : "") + "}";
            }
            w.WriteLine(scalar ? "  - serializedVersion: 2\n    curve:" : "  - curve:");
            w.WriteLine("      serializedVersion: 2\n      m_Curve:");
            for (int i=0;i<keys.Count;i++)
            {
                // Omit interior keys only on an exactly constant plateau. Endpoints,
                // occlusion boundaries, timestamps and every changing sample remain.
                if (i>0 && i+1<keys.Count)
                {
                    bool constant=true;
                    for (int c=scalar?component:0;c<(scalar?component+1:dims);c++)
                        if (Get(keys[i-1],bone,c)!=Get(keys[i],bone,c) || Get(keys[i],bone,c)!=Get(keys[i+1],bone,c)) { constant=false; break; }
                    if (constant) continue;
                }
                w.WriteLine("      - serializedVersion: 3\n        time: " + F(keys[i].Time));
                w.WriteLine("        value: " + Format(i,i,false) + "\n        inSlope: " + Format(i,Math.Max(i-1,0),true)
                    + "\n        outSlope: " + Format(i,Math.Min(i+1,keys.Count-1),true));
                w.WriteLine("        tangentMode: 0\n        weightedMode: 0");
                string weight = scalar ? "0.33333334" : (dims==3 ? "{x: 0.33333334, y: 0.33333334, z: 0.33333334}"
                    : "{x: 0.33333334, y: 0.33333334, z: 0.33333334, w: 0.33333334}");
                w.WriteLine("        inWeight: " + weight + "\n        outWeight: " + weight);
            }
            w.WriteLine("      m_PreInfinity: 2\n      m_PostInfinity: 2\n      m_RotationOrder: 4");
            if (scalar) w.WriteLine("    attribute: " + (bone<0 ? "m_LocalPosition." : "m_LocalRotation.") + "xyzw"[component]);
            w.WriteLine("    path: " + Quote(path));
            if (scalar) w.WriteLine("    classID: 4\n    script: {fileID: 0}\n    flags: 0");
        }
    }
}
