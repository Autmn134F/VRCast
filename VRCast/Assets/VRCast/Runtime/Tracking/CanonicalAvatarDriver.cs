using UnityEngine;
using VRCast.Core;

namespace VRCast.Tracking
{
    /// <summary>Displays canonical samples on Humanoid. Interpolation only bridges the
    /// gap between capture rate and draw rate; idle/face/expressions retain their channels.</summary>
    [DefaultExecutionOrder(-87)]
    public sealed class CanonicalAvatarDriver : MonoBehaviour
    {
        private FbtSidecarProcess _source;
        private AppSettings _settings;
        private CanonicalAvatarPlayback _playback;
        public bool Suspended { get; set; }
        public bool IsTracking => _playback != null && _playback.IsTracking;

        public void Initialize(Animator animator, FbtSidecarProcess source, AppSettings settings)
        {
            _source = source; _settings = settings;
            var rig = CanonicalAvatarRig.From(animator);
            if (rig != null) _playback = new CanonicalAvatarPlayback(rig);
        }
        private void Update() => _playback?.Restore();
        private void LateUpdate()
        {
            if (_playback == null || _settings == null || _source == null) return;
            bool enabledNow = !Suspended && _settings.experimentalFbtEnabled;
            FbtFrame frame = null;
            if (enabledNow) _source.TryGetFrame(out frame);
            _playback.Present(frame, Time.unscaledTime, Time.deltaTime, enabledNow,
                _settings.BodyMirror, _settings.experimentalFbtStandWhenFeetHidden, _source.OriginRevision,
                frame == null ? default : _source.Origin(frame));
        }
    }

    internal sealed class CanonicalAvatarPlayback
    {
        private readonly CanonicalAvatarRig _rig;
        private CanonicalAvatarRig.SampledAvatar _from = new CanonicalAvatarRig.SampledAvatar(), _to = new CanonicalAvatarRig.SampledAvatar();
        private readonly Quaternion[] _base = new Quaternion[(int)HumanBodyBones.LastBone], _written = new Quaternion[(int)HumanBodyBones.LastBone];
        private readonly bool[] _didWrite = new bool[(int)HumanBodyBones.LastBone];
        private Vector3 _baseHips, _writtenHips;
        private bool _wroteHips, _has, _valid, _mirror, _stand;
        private int _id, _track, _originRevision;
        private long _stamp;
        private float _arrival, _period, _stale = 1f, _weight;

        public CanonicalAvatarPlayback(CanonicalAvatarRig rig) { _rig = rig; }
        public bool IsTracking { get; private set; }

        public void Restore()
        {
            if (_rig == null) return;
            foreach (int i in _rig.Order) if (_didWrite[i])
            {
                _didWrite[i] = false;
                if (_rig.Bones[i].localRotation == _written[i]) _rig.Bones[i].localRotation = _base[i];
            }
            var hips = _rig.Bones[(int)HumanBodyBones.Hips];
            if (_wroteHips && hips.localPosition == _writtenHips) hips.localPosition = _baseHips;
            _wroteHips = false;
        }

        public void Present(FbtFrame frame, float now, float dt, bool enabled, bool mirror, bool stand,
            int originRevision, HumanOrigin origin)
        {
            if (!enabled) { _has = _valid = IsTracking = false; _weight = 0f; return; }
            bool present = frame != null && frame.SkeletonOk;
            if (present && (!_valid || frame.FrameId != _id || _mirror != mirror
                || _stand != stand || _originRevision != originRevision))
            {
                float captured = (frame.TimestampNs - _stamp) * 1e-9f;
                bool continuous = _valid && frame.TrackId == _track && frame.FrameId > _id && captured > 0 && captured < 1
                    && _mirror == mirror && _originRevision == originRevision && now - _arrival <= _stale;
                // If a new sample interrupts presentation, start at what is displayed, rather
                // than replaying an entire older sample. Cap interpolation delay at 45 ms.
                if (continuous)
                {
                    float t = _period <= 0f ? 1f : Mathf.Clamp01((now - _arrival) / _period);
                    foreach (int i in _rig.Order)
                    {
                        _from.Local[i] = _from.Drive[i] && _to.Drive[i] ? Quaternion.Slerp(_from.Local[i], _to.Local[i], t) : _to.Local[i];
                        _from.Drive[i] = _to.Drive[i];
                    }
                    _from.HipsOffset = Vector3.Lerp(_from.HipsOffset, _to.HipsOffset, t);
                }
                _period = continuous ? Mathf.Clamp(captured, 0f, .045f) : 0f;
                _stale = continuous ? Mathf.Clamp(Mathf.Max(captured, now - _arrival) * 3f, .35f, 3f) : 1f;
                _arrival = now; _id = frame.FrameId; _track = frame.TrackId; _stamp = frame.TimestampNs;
                _mirror = mirror; _stand = stand;
                _originRevision = originRevision;
                _rig.Sample(frame, _mirror, _stand, frame.PersonHeight, origin, _to);
                _has = _valid = true;
            }
            if (!present) _valid = false;
            IsTracking = present && _has && now - _arrival <= _stale;
            _weight = Mathf.MoveTowards(_weight, IsTracking ? 1f : 0f, dt / .13f);
            if (!_has || _weight <= 0f) return;
            float blend = _period <= 0 ? 1 : Mathf.Clamp01((now - _arrival) / _period);
            foreach (int i in _rig.Order)
            {
                if (!_to.Drive[i]) continue;
                var b = _rig.Bones[i];
                _base[i] = b.localRotation;
                Quaternion goal = blend >= 1f || !_from.Drive[i] ? _to.Local[i] : Quaternion.Slerp(_from.Local[i], _to.Local[i], blend);
                b.localRotation = Quaternion.Slerp(_base[i], goal, _weight);
                _written[i] = b.localRotation; _didWrite[i] = true;
            }
            var hips = _rig.Bones[(int)HumanBodyBones.Hips];
            _baseHips = hips.localPosition;
            Vector3 offset = blend >= 1f ? _to.HipsOffset : Vector3.Lerp(_from.HipsOffset, _to.HipsOffset, blend);
            hips.localPosition = Vector3.Lerp(_baseHips, _rig.RestHips + _rig.LocalOffset(offset), _weight);
            _writtenHips = hips.localPosition; _wroteHips = true;
        }
    }
}
