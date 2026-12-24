using System;
using System.Net.Sockets;
using System.Text;
using UnityEngine;

namespace VRCast.Tracking
{
    /// <summary>
    /// VRChat の OSC トラッカーへ、ワールドの位置とオイラー角を送る。
    /// 追加トラッカーは 8 個まで。頭のアドレスは位置合わせ専用で、常時は送らない。
    /// </summary>
    public sealed class FbtOscSender : IDisposable
    {
        // VRCast が一貫して割り当てる識別子（VRChat が位置から部位を割り当てる）。1 腰、2 胸、3 左足、4 右足、5 左膝、6 右膝、7 左肘、8 右肘。
        public static readonly (int Slot, string Role)[] Slots =
        {
            (1, "hips"),
            (2, "chest"),
            (3, "left_foot"),
            (4, "right_foot"),
            (5, "left_lower_leg"),
            (6, "right_lower_leg"),
            (7, "left_lower_arm"),
            (8, "right_lower_arm"),
        };

        private UdpClient _client;
        private string _host = string.Empty;
        private int _port;

        /// <summary>
        /// 宛先が変わっていれば作り直す。127.0.0.1 以外も設定できるが、既定はローカル。
        /// </summary>
        public void Ensure(string host, int port)
        {
            if (_client != null && _host == host && _port == port)
            {
                return;
            }

            Dispose();
            _host = string.IsNullOrWhiteSpace(host) ? "127.0.0.1" : host.Trim();
            _port = port;
            _client = new UdpClient();
        }

        /// <summary>
        /// アバターを使わず、受信した推定済みの人体骨格から 8 点を送る。
        /// </summary>
        internal void SendBody(FbtFrame frame, HumanOrigin origin, bool mirror)
        {
            if (_client == null || frame == null || !frame.SkeletonOk) return;
            foreach ((int slot, string role) in Slots)
            {
                var source = mirror ? MirrorRole(role) : role;
                if (!frame.TryJoint(source,out FbtJoint joint)) continue;
                // Do not publish unsupported limbs as measured trackers during partial capture.
                if (joint.Inferred && role != "hips" && role != "chest") continue;
                Vector3 position = Vector3.up * (frame.PersonHeight * CanonicalAvatarRig.HipFraction)
                    + origin.Offset(joint.Position,mirror);
                Quaternion rotation = origin.Orientation(joint.Rotation,mirror);
                Send($"/tracking/trackers/{slot}/position", position);
                Send($"/tracking/trackers/{slot}/rotation", rotation.eulerAngles);
            }
        }
        private static string MirrorRole(string role) => role.StartsWith("left_",StringComparison.Ordinal)
            ? "right_" + role.Substring(5) : role.StartsWith("right_",StringComparison.Ordinal) ? "left_" + role.Substring(6) : role;

        /// <summary>
        /// 頭の回転を 1 回だけ送り、VRChat のヨー合わせに使う。9 個目のトラッカーにはしない。
        /// </summary>
        internal void SendHeadAlignment(FbtFrame frame, HumanOrigin origin, bool mirror)
        {
            if (_client == null || frame == null || !frame.SkeletonOk || !frame.TryJoint("head", out FbtJoint head))
            {
                return;
            }

            Send("/tracking/trackers/head/rotation", origin.Orientation(head.Rotation,mirror).eulerAngles);
        }

        /// <summary>
        /// アドレスと float 3 つの OSC 1.0 メッセージ。
        /// </summary>
        public static byte[] Message(string address, Vector3 value)
        {
            byte[] addressBytes = Pad(Encoding.ASCII.GetBytes(address + "\0"));
            byte[] tag = Pad(Encoding.ASCII.GetBytes(",fff\0"));
            var packet = new byte[addressBytes.Length + tag.Length + 12];
            Buffer.BlockCopy(addressBytes, 0, packet, 0, addressBytes.Length);
            Buffer.BlockCopy(tag, 0, packet, addressBytes.Length, tag.Length);
            WriteFloat(packet, addressBytes.Length + tag.Length, value.x);
            WriteFloat(packet, addressBytes.Length + tag.Length + 4, value.y);
            WriteFloat(packet, addressBytes.Length + tag.Length + 8, value.z);
            return packet;
        }

        public void Dispose()
        {
            if (_client != null)
            {
                _client.Dispose();
                _client = null;
            }
        }

        private void Send(string address, Vector3 value)
        {
            byte[] packet = Message(address, value);
            _client.Send(packet, packet.Length, _host, _port);
        }

        private static byte[] Pad(byte[] source)
        {
            int size = (source.Length + 3) & ~3;
            if (size == source.Length)
            {
                return source;
            }

            var padded = new byte[size];
            Buffer.BlockCopy(source, 0, padded, 0, source.Length);
            return padded;
        }

        private static void WriteFloat(byte[] packet, int offset, float value)
        {
            byte[] bytes = BitConverter.GetBytes(value);
            if (BitConverter.IsLittleEndian)
            {
                Array.Reverse(bytes);
            }

            Buffer.BlockCopy(bytes, 0, packet, offset, 4);
        }
    }
}
