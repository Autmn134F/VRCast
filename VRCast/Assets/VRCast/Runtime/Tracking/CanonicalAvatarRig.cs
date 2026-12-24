using System;
using System.Collections.Generic;
using System.Text;
using UnityEngine;

namespace VRCast.Tracking
{
    /// <summary>A rigid change of display origin; never estimates the actor or integrates motion.</summary>
    internal readonly struct HumanOrigin
    {
        public readonly Vector3 Anchor;
        public readonly Quaternion Turn;
        public HumanOrigin(Vector3 anchor, float yaw)
        { Anchor = anchor; Turn = Quaternion.AngleAxis(-yaw, Vector3.up); }

        public Vector3 Offset(Vector3 world, bool mirror)
        {
            Vector3 p = Turn * (world - Anchor);
            return mirror ? new Vector3(-p.x, p.y, p.z) : p;
        }
        public Quaternion Orientation(Quaternion delta, bool mirror)
        {
            Quaternion q = Turn * delta;
            return mirror ? new Quaternion(q.x, -q.y, -q.z, q.w) : q;
        }
        internal static bool TryCalibrate(FbtFrame f, out HumanOrigin origin)
        {
            origin = default;
            if (f == null || !f.SkeletonOk || f.TrackId < 0 || !f.TryJoint("hips",out var hip)) return false;
            // The pelvis is reconstructed, never a literal sensor landmark. Require
            // actual projected hip/shoulder support, not a stale all-inferred hold.
            int support=0;
            foreach (var j in f.Joints) if (!j.Inferred && (j.Role == "left_upper_arm" || j.Role == "right_upper_arm"
                || j.Role == "left_upper_leg" || j.Role == "right_upper_leg")) ++support;
            if (support < 2) return false;
            origin = new HumanOrigin(hip.Position,HumanoidRetarget.YawOf(hip.Rotation));
            return true;
        }
        public static HumanOrigin Default(float height, float floor)
            => new HumanOrigin(Vector3.up * (floor + height * CanonicalAvatarRig.HipFraction), 0f);
    }

    /// <summary>Bind once from the avatar's own Humanoid reference. The only inputs changing
    /// per sample are the solved actor rotations and pelvis translation. No landmark IK,
    /// depth estimation, contact solver, or filter runs in Unity. The endpoint adaptation below only accounts for avatar proportions.</summary>
    internal sealed class CanonicalAvatarRig
    {
        internal const float HipFraction = .532f;
        internal static readonly string[] Roles = RoleNames();
        public readonly Transform Root;
        public readonly Transform[] Bones;
        public readonly int[] Order;
        public readonly Vector3 RestHips;
        private readonly Quaternion[] _bind, _targets, _restLocal;
        private readonly int[] _parents;
        private readonly Quaternion[] _restHelperTail;
        private readonly Transform[][] _helpers;
        private readonly Quaternion _basis, _invBasis;
        private readonly float _legHeight;
        private readonly SampledAvatar _lastSupported = new SampledAvatar();
        private int _supportedTrack = -1;
        private bool _supportedMirror, _supportedStand;
        private HumanOrigin _supportedOrigin;
        private readonly Vector3[] _restPosition;
        private static readonly int[,] Leg = {
            { (int)HumanBodyBones.LeftUpperLeg,(int)HumanBodyBones.LeftLowerLeg,(int)HumanBodyBones.LeftFoot },
            { (int)HumanBodyBones.RightUpperLeg,(int)HumanBodyBones.RightLowerLeg,(int)HumanBodyBones.RightFoot } };

        public static CanonicalAvatarRig From(Animator animator)
        {
            if (animator == null || !animator.isHuman || animator.avatar == null) return null;
            var bones = new Transform[(int)HumanBodyBones.LastBone];
            for (int i = 0; i < bones.Length; i++)
                if (!HumanoidRetarget.IsExcluded(i)) bones[i] = animator.GetBoneTransform((HumanBodyBones)i);
            if (bones[(int)HumanBodyBones.Hips] == null) return null;
            return new CanonicalAvatarRig(animator.transform, bones, animator.avatar.humanDescription.skeleton);
        }

        internal CanonicalAvatarRig(Transform root, Transform[] bones, SkeletonBone[] reference = null)
        {
            Root = root; Bones = bones;
            var named = new Dictionary<string, SkeletonBone>(StringComparer.Ordinal);
            if (reference != null) foreach (var b in reference) if (!string.IsNullOrEmpty(b.name)) named[b.name] = b;
            var bind = new Dictionary<Transform, Rest>();
            var mapped = new Dictionary<Transform, int>();
            var order = new List<int>();
            _bind = new Quaternion[bones.Length]; _targets = new Quaternion[bones.Length];
            _parents = new int[bones.Length]; _restLocal = new Quaternion[bones.Length];
            _restHelperTail = new Quaternion[bones.Length]; _helpers = new Transform[bones.Length][];
            var p = new Vector3[bones.Length]; _restPosition = p;
            Rest RootRest(Transform node)
            {
                if (node == root || node == null) return Rest.Identity;
                if (bind.TryGetValue(node, out var known)) return known;
                var parent = RootRest(node.parent);
                bool described = named.TryGetValue(node.name, out var describedBone);
                var result = parent.Child(described ? describedBone.position : node.localPosition,
                    described ? describedBone.rotation : node.localRotation, described ? describedBone.scale : node.localScale);
                bind.Add(node, result);
                return result;
            }
            for (int i = 0; i < bones.Length; ++i)
            {
                if (bones[i] == null || HumanoidRetarget.IsExcluded(i)) continue;
                Rest b = RootRest(bones[i]);
                _bind[i] = b.R; p[i] = b.P;
                _restLocal[i] = named.TryGetValue(bones[i].name, out var spec) ? spec.rotation : bones[i].localRotation; mapped[bones[i]] = i; order.Add(i);
            }
            int Depth(int i) { int d = 0; for (var t = bones[i]; t != null && t != root; t = t.parent) ++d; return d; }
            order.Sort((a,b) => Depth(a).CompareTo(Depth(b)));
            Order = order.ToArray();
            foreach (int i in Order)
            {
                var parent = bones[i].parent;
                Quaternion tail = Quaternion.identity;
                int parentIndex = -1;
                var helpers = new List<Transform>();
                while (parent != null && parent != root)
                {
                    if (mapped.TryGetValue(parent, out int other)) { parentIndex = other; break; }
                    helpers.Add(parent);
                    tail = (named.TryGetValue(parent.name,out var helperRest) ? helperRest.rotation : parent.localRotation) * tail;
                    parent = parent.parent;
                }
                _parents[i] = parentIndex;
                _restHelperTail[i] = tail; helpers.Reverse(); _helpers[i] = helpers.ToArray();
            }
            int hip = (int)HumanBodyBones.Hips;
            RestHips = bones[hip] == null ? Vector3.zero : named.TryGetValue(bones[hip].name,out var restHip) ? restHip.position : bones[hip].localPosition;
            Vector3 right = Difference(HumanBodyBones.LeftUpperArm, HumanBodyBones.RightUpperArm, bones, p);
            if (right.sqrMagnitude < .000001f) right = Difference(HumanBodyBones.LeftUpperLeg, HumanBodyBones.RightUpperLeg, bones, p);
            Vector3 up = Difference(HumanBodyBones.Hips, HumanBodyBones.Head, bones, p);
            if (up.sqrMagnitude < .000001f) up = Vector3.up;
            Vector3 forward = Vector3.Cross(right, up);
            _basis = forward.sqrMagnitude > .000001f ? Quaternion.LookRotation(forward, up) : Quaternion.identity;
            _invBasis = Quaternion.Inverse(_basis);
            float height = 0f;
            foreach (var foot in new[] { HumanBodyBones.LeftFoot, HumanBodyBones.RightFoot, HumanBodyBones.LeftToes, HumanBodyBones.RightToes })
                if (bones[(int)foot] != null) height = Mathf.Max(height, Vector3.Dot(p[hip] - p[(int)foot], _basis * Vector3.up));
            _legHeight = height > .0001f ? height : (up.magnitude > .0001f ? up.magnitude * 1.35f : 1f);
            // A modeled A-pose is not a T-pose. Align each limb's reference long axis once;
            // retain its imported twist and local coordinate axes. No actor positions involved.
            void Axis(HumanBodyBones a, HumanBodyBones b, Vector3 direction)
            {
                Vector3 original = Difference(a, b, bones, p);
                if (original.sqrMagnitude > .0000001f)
                    _bind[(int)a] = Quaternion.FromToRotation(original, _basis * direction) * _bind[(int)a];
            }
            Axis(HumanBodyBones.LeftUpperArm, HumanBodyBones.LeftLowerArm, Vector3.left);
            Axis(HumanBodyBones.LeftLowerArm, HumanBodyBones.LeftHand, Vector3.left);
            Axis(HumanBodyBones.RightUpperArm, HumanBodyBones.RightLowerArm, Vector3.right);
            Axis(HumanBodyBones.RightLowerArm, HumanBodyBones.RightHand, Vector3.right);
            Axis(HumanBodyBones.LeftHand, HumanBodyBones.LeftMiddleProximal, Vector3.left);
            Axis(HumanBodyBones.RightHand, HumanBodyBones.RightMiddleProximal, Vector3.right);
            Axis(HumanBodyBones.LeftUpperLeg, HumanBodyBones.LeftLowerLeg, Vector3.down);
            Axis(HumanBodyBones.RightUpperLeg, HumanBodyBones.RightLowerLeg, Vector3.down);
            Axis(HumanBodyBones.LeftLowerLeg, HumanBodyBones.LeftFoot, Vector3.down);
            Axis(HumanBodyBones.RightLowerLeg, HumanBodyBones.RightFoot, Vector3.down);
            // Terminal bones have no measurable longitudinal axis. Carry their parent's
            // rest correction; a rotated bind wrist on an A-pose must not keep an A-pose tilt.
            void Inherit(HumanBodyBones child, HumanBodyBones parent)
            {
                var c = bones[(int)child]; var b = bones[(int)parent];
                if (c != null && b != null) _bind[(int)child] = _bind[(int)parent] * Quaternion.Inverse(RootRest(b).R) * RootRest(c).R;
            }
            if (bones[(int)HumanBodyBones.LeftMiddleProximal] == null) Inherit(HumanBodyBones.LeftHand, HumanBodyBones.LeftLowerArm);
            if (bones[(int)HumanBodyBones.RightMiddleProximal] == null) Inherit(HumanBodyBones.RightHand, HumanBodyBones.RightLowerArm);
            // Finger rays preserve the avatar's spread and thumb opposition, while moving
            // the imported whole hand from its A-pose into the shared neutral hand plane.
            foreach (int i in Order) if (Finger(i))
            {
                int h = i < (int)HumanBodyBones.RightThumbProximal ? (int)HumanBodyBones.LeftHand : (int)HumanBodyBones.RightHand;
                if (bones[h] != null) _bind[i] = _bind[h] * Quaternion.Inverse(RootRest(bones[h]).R) * RootRest(bones[i]).R;
            }
        }

        // Captures a hierarchy without temporarily moving transforms in the scene. Basis
        // vectors include nonuniform scale and helper-node shear in descendant positions.
        private struct Rest
        {
            public Vector3 P, X, Y, Z;
            public Quaternion R;
            public static Rest Identity => new Rest { R = Quaternion.identity, X = Vector3.right, Y = Vector3.up, Z = Vector3.forward };
            private Vector3 Apply(Vector3 v) => X*v.x + Y*v.y + Z*v.z;
            public Rest Child(Vector3 p, Quaternion q, Vector3 scale) => new Rest {
                P = P + Apply(p), R = R*q, X = Apply(q*Vector3.right)*scale.x,
                Y = Apply(q*Vector3.up)*scale.y, Z = Apply(q*Vector3.forward)*scale.z };
        }

        private static Vector3 Difference(HumanBodyBones a, HumanBodyBones b, Transform[] bones, Vector3[] p)
            => bones[(int)a] == null || bones[(int)b] == null ? Vector3.zero : p[(int)b] - p[(int)a];

        private static string[] RoleNames()
        {
            var names = new string[(int)HumanBodyBones.LastBone];
            for (int i = 0; i < names.Length; ++i)
            {
                string n = ((HumanBodyBones)i).ToString();
                var b = new StringBuilder(n.Length + 4);
                foreach (char ch in n)
                { if (b.Length > 0 && char.IsUpper(ch)) b.Append('_'); b.Append(char.ToLowerInvariant(ch)); }
                names[i] = b.ToString();
            }
            return names;
        }
        private static bool Finger(int i) => i >= (int)HumanBodyBones.LeftThumbProximal && i <= (int)HumanBodyBones.RightLittleDistal;
        private static int LegSide(int i)
        {
            switch ((HumanBodyBones)i)
            {
                case HumanBodyBones.LeftUpperLeg: case HumanBodyBones.LeftLowerLeg: case HumanBodyBones.LeftFoot: case HumanBodyBones.LeftToes: return 0;
                case HumanBodyBones.RightUpperLeg: case HumanBodyBones.RightLowerLeg: case HumanBodyBones.RightFoot: case HumanBodyBones.RightToes: return 1;
                default: return -1;
            }
        }
        private static bool Observed(FbtFrame f, string role) => f.TryJoint(role, out var j) && !j.Inferred;

        public void Sample(FbtFrame frame, bool mirror, bool stand, float height, HumanOrigin origin, SampledAvatar result, bool liveBase = true)
        {
            // Do not displace the entire skeleton to a fixed hip every frame. Adapt the
            // actor's true metric displacement to this avatar's rest leg length once.
            bool solved = frame != null && frame.SkeletonOk;
            bool holding = solved && !frame.HasObservedJoint;
            if (holding && _supportedTrack == frame.TrackId && mirror == _supportedMirror && stand == _supportedStand
                && _supportedOrigin.Anchor == origin.Anchor && _supportedOrigin.Turn == origin.Turn)
            {
                // A solver hold explicitly marks even previously seen feet/fingers inferred.
                // Preserve the displayed avatar pose instead of interpreting that flag as
                // 21 new per-limb visibility changes or undoing a shape-specific correction.
                result.CopyFrom(_lastSupported);
                return;
            }
            if (!solved) _supportedTrack = -1;
            var hip = default(FbtJoint);
            bool hasHip = solved && frame.TryJoint("hips", out hip);
            result.HipsOffset = hasHip
                ? _basis * origin.Offset(hip.Position, mirror) * (_legHeight / Mathf.Max(.05f, height * HipFraction))
                : Vector3.zero;
            bool left = solved && (Observed(frame,"left_foot") || Observed(frame,"left_lower_leg"));
            bool right = solved && (Observed(frame,"right_foot") || Observed(frame,"right_lower_leg"));
            Quaternion upright = hasHip ? Quaternion.AngleAxis(HumanoidRetarget.YawOf(hip.Rotation), Vector3.up) : Quaternion.identity;
            foreach (int i in Order)
            {
                int src = mirror ? HumanoidRetarget.Mirror[i] : i;
                int side = LegSide(src);
                bool hiddenLeg = !holding && (side == 0 && !left || side == 1 && !right);
                var joint = default(FbtJoint);
                bool drive = solved && frame.TryJoint(Roles[src], out joint) && (!Finger(i) || !joint.Inferred);
                if (hiddenLeg) drive = solved && stand;
                // Use the actual nonmapped transform tail, including authored helper/twist
                // rotations, and parent's sampled target. Never write those transforms.
                Quaternion parentWorld = ParentWorld(i,liveBase);
                if (drive)
                {
                    Quaternion delta = origin.Orientation(hiddenLeg ? upright : joint.Rotation, mirror);
                    _targets[i] = _basis * delta * _invBasis * _bind[i];
                    result.Local[i] = Quaternion.Inverse(parentWorld) * _targets[i];
                }
                else
                {
                    result.Local[i] = liveBase ? Bones[i].localRotation : _restLocal[i];
                    _targets[i] = parentWorld * result.Local[i];
                }
                result.Drive[i] = drive;
            }
            if (hasHip && !holding)
                for (int side = 0; side < 2; side++) MatchAvatarAnkle(side, frame, hip, mirror, origin,
                    _legHeight / Mathf.Max(.05f,height * HipFraction),liveBase,result);
            if (solved && !holding)
            {
                _lastSupported.CopyFrom(result); _supportedTrack=frame.TrackId;
                _supportedMirror=mirror; _supportedStand=stand; _supportedOrigin=origin;
            }
        }

        private Quaternion ParentWorld(int i,bool liveBase)
        {
            Quaternion tail = _restHelperTail[i];
            if (liveBase && _helpers[i].Length > 0)
            {
                tail=Quaternion.identity;
                foreach (var h in _helpers[i]) tail *= h.localRotation;
            }
            int p=_parents[i];
            return (p<0 ? Quaternion.identity : _targets[p])*tail;
        }

        // A stylized avatar can have a 2:1 thigh/shin ratio even though its actor is
        // close to 1:1. Copying rotations then loses the *already solved* ankle even
        // with exact FK. Only for a measured, substantially different ratio, map its
        // endpoint and retain the actor's bend plane. No lock, floor, time state,
        // joint detection, feedback into the actor, or changes to the avatar lengths.
        private void MatchAvatarAnkle(int side,FbtFrame f,FbtJoint pelvis,bool mirror,HumanOrigin origin,
            float scale,bool liveBase,SampledAvatar result)
        {
            int a=Leg[side,0],b=Leg[side,1],c=Leg[side,2],hip=(int)HumanBodyBones.Hips;
            if (!result.Drive[a] || !result.Drive[b] || !result.Drive[c]) return;
            int src=mirror ? 1-side : side;
            if (!f.TryJoint(Roles[Leg[src,0]],out var upper) || !f.TryJoint(Roles[Leg[src,1]],out var lower)
                || !f.TryJoint(Roles[Leg[src,2]],out var foot) || lower.Inferred || foot.Inferred) return;
            float aLen=(_restPosition[b]-_restPosition[a]).magnitude,bLen=(_restPosition[c]-_restPosition[b]).magnitude;
            Vector3 h1=lower.Position-upper.Position,h2=foot.Position-lower.Position;
            float humanLength=h1.magnitude+h2.magnitude, avatarLength=aLen+bLen;
            if (aLen<.0001f || bLen<.0001f || humanLength<.0001f) return;
            float ratioGap=Mathf.Abs(aLen/avatarLength-h1.magnitude/humanLength);
            float w=Mathf.InverseLerp(.035f,.095f,ratioGap);
            if (w<=0) return;
            Vector3 A(Vector3 v) => _basis*(mirror ? new Vector3(-v.x,v.y,v.z) : v);
            var restLateral=_restPosition[a]-_restPosition[hip];
            Vector3 actorRest=Quaternion.Inverse(pelvis.Rotation)*(upper.Position-pelvis.Position)
                +Quaternion.Inverse(upper.Rotation)*h1+Quaternion.Inverse(lower.Rotation)*h2;
            Vector3 down=_basis*Vector3.down;
            Vector3 restDifference=restLateral+down*avatarLength-A(actorRest)*scale;
            Quaternion bodyTurn=_targets[hip]*Quaternion.Inverse(_bind[hip]);
            Vector3 stanceYaw=_basis*Vector3.up;
            var yaw=Quaternion.AngleAxis(HumanoidRetarget.YawOf(origin.Orientation(pelvis.Rotation,mirror)),stanceYaw);
            Vector3 goal=A(origin.Turn*(foot.Position-pelvis.Position))*scale+yaw*restDifference-bodyTurn*restLateral;
            Vector3 thigh=(_targets[a]*Quaternion.Inverse(_bind[a]))*down*aLen;
            Vector3 shin=(_targets[b]*Quaternion.Inverse(_bind[b]))*down*bLen;
            float dist=goal.magnitude;
            if (dist<.001f*avatarLength || (goal-thigh-shin).sqrMagnitude < 1e-8f*avatarLength*avatarLength) return;
            Vector3 axis=goal/dist;
            dist=Mathf.Clamp(dist,Mathf.Abs(aLen-bLen)+.00001f*avatarLength,avatarLength);
            Vector3 pole=Vector3.ProjectOnPlane(thigh,axis);
            if (pole.sqrMagnitude<.00001f*aLen*aLen)
                pole=Vector3.ProjectOnPlane(A(origin.Turn*h1),axis);
            if (pole.sqrMagnitude<.00001f*aLen*aLen)
                pole=Vector3.ProjectOnPlane(A(origin.Turn*(upper.Rotation*Vector3.forward)),axis);
            if (pole.sqrMagnitude<.000001f) return;
            float along=(dist*dist+aLen*aLen-bLen*bLen)/(2*dist);
            Vector3 knee=axis*along+pole.normalized*Mathf.Sqrt(Mathf.Max(0f,aLen*aLen-along*along));
            var qa=Quaternion.FromToRotation(thigh,knee)*_targets[a];
            var qb=Quaternion.FromToRotation(shin,axis*dist-knee)*_targets[b];
            _targets[a]=Quaternion.Slerp(_targets[a],qa,w);
            _targets[b]=Quaternion.Slerp(_targets[b],qb,w);
            result.Local[a]=Quaternion.Inverse(ParentWorld(a,liveBase))*_targets[a];
            result.Local[b]=Quaternion.Inverse(ParentWorld(b,liveBase))*_targets[b];
            // Keep the transmitted foot rotation absolute (only its parent was changed).
            result.Local[c]=Quaternion.Inverse(ParentWorld(c,liveBase))*_targets[c];
        }

        public Vector3 LocalOffset(Vector3 offset)
        {
            Transform parent = Bones[(int)HumanBodyBones.Hips].parent;
            return parent == null ? Root.TransformVector(offset) : parent.InverseTransformVector(Root.TransformVector(offset));
        }

        internal sealed class SampledAvatar
        {
            public readonly Quaternion[] Local = new Quaternion[(int)HumanBodyBones.LastBone];
            public readonly bool[] Drive = new bool[(int)HumanBodyBones.LastBone];
            public Vector3 HipsOffset;
            public void CopyFrom(SampledAvatar other)
            {
                Array.Copy(other.Local,Local,Local.Length); Array.Copy(other.Drive,Drive,Drive.Length);
                HipsOffset=other.HipsOffset;
            }
        }
    }
}
