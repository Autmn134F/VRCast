using System;
using System.Collections.Generic;
using System.Globalization;
using System.Text.RegularExpressions;
using UnityEngine;

namespace VRCast.Tracking
{
    public readonly struct FbtInstallProgress
    {
        public int Index { get; }
        public int Count { get; }
        public float ItemFraction { get; }
        public string Label { get; }
        public FbtInstallProgress(int index, int count, float fraction, string label)
        { Index = index; Count = count; ItemFraction = fraction; Label = label; }
    }

    public static class FbtPacket
    {
        public const int ProtocolVersion = 5;
        private static readonly Regex Step = new Regex(@"^(\d+)\s*/\s*(\d+)(?:\s+(.*))?$");
        private static readonly Regex Percent = new Regex(@"(?<!\d)(\d{1,3})\s*%");

        public static bool TryParseInstallProgress(string text, out FbtInstallProgress progress)
        {
            progress = default;
            var step = Step.Match((text ?? "").Trim());
            if (!step.Success || !int.TryParse(step.Groups[1].Value, out int index)
                || !int.TryParse(step.Groups[2].Value, out int count) || count < 1 || index > count) return false;
            string label = step.Groups[3].Value;
            var pct = Percent.Match(label);
            float fraction = pct.Success && int.TryParse(pct.Groups[1].Value, out int p) && p <= 100 ? p / 100f : -1f;
            progress = new FbtInstallProgress(index, count, fraction, label);
            return true;
        }

        public static bool TryParseStatus(string line, out FbtStatusMessage status)
        {
            status = null;
            if (string.IsNullOrEmpty(line) || !line.StartsWith("STATUS:", StringComparison.Ordinal)) return false;
            try { status = JsonUtility.FromJson<FbtStatusMessage>(line.Substring(7).Trim()); }
            catch (ArgumentException) { return false; }
            return status != null && status.version == ProtocolVersion;
        }

        public static bool TryParseFrame(string json, out FbtFrame frame)
        {
            frame = null;
            if (string.IsNullOrWhiteSpace(json)) return false;
            FbtFrameMessage m;
            try { m = JsonUtility.FromJson<FbtFrameMessage>(json); }
            catch (ArgumentException) { return false; }
            if (m == null || m.version != ProtocolVersion || m.frame_id < 0 || !Finite(m.floor_y)
                || !long.TryParse(m.timestamp_ns, NumberStyles.None, CultureInfo.InvariantCulture, out long stamp)
                || stamp < 0 || (m.joints != null && m.joints.Length > 128)) return false;
            var joints = new List<FbtJoint>(m.joints?.Length ?? 0);
            var roles = new HashSet<string>(StringComparer.Ordinal);
            if (m.skeleton_ok && m.joints != null)
                foreach (var j in m.joints)
                {
                    if (j == null || string.IsNullOrEmpty(j.role) || !Valid(j.position, 3) || !Valid(j.rotation, 4)
                        || !Finite(j.confidence) || (j.tracking_state != "observed" && j.tracking_state != "inferred")) continue;
                    var r = new Quaternion(j.rotation[0], j.rotation[1], j.rotation[2], j.rotation[3]);
                    float length = r.x*r.x + r.y*r.y + r.z*r.z + r.w*r.w;
                    if (length < .25f || length > 4f || !roles.Add(j.role)) continue;
                    joints.Add(new FbtJoint { Role = j.role, Position = new Vector3(j.position[0], j.position[1], j.position[2]),
                        Rotation = Quaternion.Normalize(r), Confidence = Mathf.Clamp01(j.confidence),
                        Inferred = j.tracking_state == "inferred" });
                }
            frame = new FbtFrame { FrameId = m.frame_id, TrackId = m.track_id, TimestampNs = stamp,
                SkeletonOk = m.skeleton_ok && m.track_id >= 0 && m.person_height > 0f && m.person_height <= 3f && roles.Contains("hips"), FloorY = m.floor_y, PersonHeight = m.person_height,
                LeftFootContact = m.left_foot_contact, RightFootContact = m.right_foot_contact, Joints = joints.ToArray() };
            return true;
        }

        private static bool Finite(float x) => !float.IsInfinity(x) && !float.IsNaN(x);
        private static bool Valid(float[] values, int count)
        {
            if (values == null || values.Length != count) return false;
            for (int i = 0; i < count; ++i) if (!Finite(values[i])) return false;
            return true;
        }
    }
}
