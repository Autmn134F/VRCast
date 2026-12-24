using System;
using UnityEngine;

namespace VRCast.Tracking
{
    // v5 is the only wire contract. Positions are absolute metres in the human tracking
    // space (+X subject's right, +Y up, +Z toward the camera); rotations are cumulative
    // deltas from the human T-pose, NOT avatar-local rotations.
    [Serializable]
    public sealed class FbtJointMessage
    {
        public string role, tracking_state;
        public float[] position, rotation, pixel;
        public float confidence;
    }

    [Serializable]
    public sealed class FbtFrameMessage
    {
        public int version, frame_id, track_id, input_width, input_height;
        public string timestamp_ns;
        public bool skeleton_ok, left_foot_contact, right_foot_contact;
        public float floor_y, person_height;
        public FbtJointMessage[] joints;
    }

    [Serializable]
    public sealed class FbtStatusMessage
    {
        public int version, input_width, input_height, observed_count;
        public float input_fps, detect_fps, infer_fps, infer_ms, detect_ms, pose_ms, hands_ms, solve_ms, reliability;
        public string state, camera, device, model, error, message, track_state, track_reason;
    }

    public struct FbtJoint
    {
        public string Role;
        public Vector3 Position;
        public Quaternion Rotation;
        public float Confidence;
        public bool Inferred;
    }

    public sealed class FbtFrame
    {
        public int FrameId, TrackId;
        public long TimestampNs;
        public bool SkeletonOk, LeftFootContact, RightFootContact;
        public float FloorY, PersonHeight;
        public FbtJoint[] Joints = Array.Empty<FbtJoint>();

        public bool HasObservedJoint
        {
            get { foreach (var j in Joints) if (!j.Inferred) return true; return false; }
        }

        public bool TryJoint(string role, out FbtJoint joint)
        {
            foreach (FbtJoint item in Joints)
                if (item.Role == role) { joint = item; return true; }
            joint = default;
            return false;
        }
    }

    public sealed class FbtPoseBuffer
    {
        private FbtFrame _latest;
        public bool Push(FbtFrame frame)
        {
            if (frame == null || (_latest != null && (frame.FrameId <= _latest.FrameId
                || frame.TimestampNs <= _latest.TimestampNs))) return false;
            _latest = frame;
            return true;
        }
        public bool TryGet(out FbtFrame frame) { frame = _latest; return frame != null; }
        public void Clear() { _latest = null; }
    }
}
