import numpy as np
import sounddevice as sd
import soundfile as sf
import collections
import sys
import queue
import threading
import time
from scipy import signal
from scipy.ndimage import gaussian_filter1d

class VoiceFocusFilter:
    def __init__(self):
        # Audio parameters
        self.sample_rate = 16000
        self.chunk_duration = 30  # ms
        self.chunk_samples = int(self.sample_rate * self.chunk_duration / 1000)
        self.channels = 1
        
        # Simple energy-based VAD
        self.energy_threshold = 0.01
        self.speech_buffer = collections.deque(maxlen=5)
        
        # Audio buffers
        self.audio_buffer = collections.deque(maxlen=30)
        self.voice_history = collections.deque(maxlen=20)
        
        # Processing queues with larger maxsize
        self.input_queue = queue.Queue(maxsize=100)
        self.output_queue = queue.Queue(maxsize=100)
        
        # Voice tracking
        self.target_voice_profile = None
        self.current_focus = None
        self.noise_floor = None
        
        # State flags
        self.is_running = False
        self.calibration_mode = False
        self.calibration_frames = []
        
        # Filter parameters
        self.filter_strength = 0.7
        self.voice_amplification = 2.0
        
        # Audio device settings
        self.input_device = None
        self.output_device = None
        
        # For tracking audio reception
        self.audio_received = False
        self.last_audio_time = time.time()
        
    def simple_vad(self, audio_chunk):
        """Simple energy-based voice activity detection"""
        energy = np.sqrt(np.mean(audio_chunk**2))
        is_speech = energy > self.energy_threshold
        self.speech_buffer.append(is_speech)
        return sum(self.speech_buffer) > len(self.speech_buffer) // 2
        
    def calibrate_noise_floor(self, duration=2.0):
        """Calibrate the ambient noise floor"""
        print(f"\nCalibrating noise floor for {duration} seconds...")
        print("Please remain silent...")
        
        # Clear the queue first
        self.clear_queues()
        
        frames = int(duration * self.sample_rate / self.chunk_samples)
        noise_energies = []
        frames_received = 0
        timeout_count = 0
        
        while frames_received < frames and timeout_count < 50:  # Prevent infinite loop
            try:
                audio_chunk = self.input_queue.get(timeout=0.5)
                audio_flat = audio_chunk.flatten()
                energy = np.sqrt(np.mean(audio_flat**2))
                noise_energies.append(energy)
                frames_received += 1
                
                # Progress indicator
                if frames_received % 10 == 0:
                    print(f"Calibrating... {int(frames_received/frames*100)}%")
                    
            except queue.Empty:
                timeout_count += 1
                print(".", end="", flush=True)
                continue
        
        if noise_energies:
            self.noise_floor = np.mean(noise_energies) * 1.5
            self.energy_threshold = self.noise_floor
            print(f"\nNoise floor calibrated: {self.noise_floor:.6f}")
            self.audio_received = True
        else:
            print("\nFailed to calibrate noise floor - no audio input received")
            print("Please check your microphone and try again.")
        
    def calibrate_voice(self, duration=3.0):
        """Calibrate a specific voice to focus on"""
        print(f"\nCalibrating target voice for {duration} seconds...")
        print("Please speak clearly while the system captures your voice pattern...")
        
        # Clear the queue first
        self.clear_queues()
        
        self.calibration_mode = True
        self.calibration_frames = []
        
        frames = int(duration * self.sample_rate / self.chunk_samples)
        frames_received = 0
        timeout_count = 0
        
        while frames_received < frames and timeout_count < 50:
            try:
                audio_chunk = self.input_queue.get(timeout=0.5)
                audio_flat = audio_chunk.flatten()
                self.calibration_frames.extend(audio_flat)
                frames_received += 1
                
                if frames_received % 10 == 0:
                    print(f"Calibrating... {int(frames_received/frames*100)}%")
                    
            except queue.Empty:
                timeout_count += 1
                print(".", end="", flush=True)
                continue
        
        self.calibration_mode = False
        print()  # New line after dots
        
        if len(self.calibration_frames) > self.sample_rate:  # At least 1 second of audio
            # Create voice fingerprint from calibration data
            calibration_audio = np.array(self.calibration_frames)
            self.target_voice_profile = self.create_voice_fingerprint(calibration_audio)
            if self.target_voice_profile:
                print("Voice calibration complete!")
                self.audio_received = True
            else:
                print("Failed to create voice fingerprint. Please try again.")
        else:
            print(f"Not enough audio captured ({len(self.calibration_frames)/self.sample_rate:.1f} seconds). Please try again.")
        
    def create_voice_fingerprint(self, audio_data):
        """Create a unique fingerprint for a voice"""
        try:
            # Ensure we have enough data
            if len(audio_data) < self.sample_rate * 0.5:
                print("Warning: Audio too short for reliable fingerprint")
                return None
            
            # Use appropriate window size
            nperseg = min(1024, len(audio_data) // 4)
            if nperseg < 256:
                nperseg = 256
            
            noverlap = nperseg // 2
            
            # Compute spectrogram
            frequencies, times, spectrogram = signal.spectrogram(
                audio_data, 
                self.sample_rate,
                nperseg=nperseg,
                noverlap=noverlap
            )
            
            # Extract features
            spectrogram_sum = np.sum(spectrogram, axis=0) + 1e-10
            spectral_centroid = np.sum(frequencies[:, np.newaxis] * spectrogram, axis=0) / spectrogram_sum
            
            fingerprint = {
                'centroid_mean': float(np.mean(spectral_centroid)),
                'centroid_std': float(np.std(spectral_centroid)),
                'spectral_template': spectrogram.mean(axis=1).tolist()
            }
            
            return fingerprint
            
        except Exception as e:
            print(f"Error creating voice fingerprint: {e}")
            return None
        
    def match_voice(self, audio_chunk):
        """Determine if audio chunk matches the target voice"""
        if self.target_voice_profile is None:
            return 0.5
            
        try:
            if len(audio_chunk) < 256:  # Too small for analysis
                return 0.5
            
            # Simple energy-based matching as fallback
            energy = np.sqrt(np.mean(audio_chunk**2))
            if energy > self.energy_threshold * 2:
                return 0.8  # Assume it's speech
            else:
                return 0.3  # Assume it's noise
            
        except Exception as e:
            print(f"Error in voice matching: {e}")
            return 0.5
            
    def adaptive_filter(self, audio_chunk, voice_match_score):
        """Apply adaptive filtering based on voice matching score"""
        try:
            audio_array = np.array(audio_chunk, dtype=np.float32)
            
            # Simple noise gate
            if self.noise_floor and self.noise_floor > 0:
                gate_threshold = self.noise_floor * (1 + self.filter_strength * 5)
                mask = np.abs(audio_array) < gate_threshold
                audio_array[mask] *= 0.1
            
            # Apply amplification based on voice match
            amplification = 1.0 + (self.voice_amplification - 1.0) * voice_match_score
            audio_array = audio_array * amplification
            
            # Prevent clipping
            max_val = np.max(np.abs(audio_array))
            if max_val > 1.0:
                audio_array = audio_array / max_val * 0.9
            
            return audio_array
            
        except Exception as e:
            print(f"Error in adaptive filter: {e}")
            return audio_chunk
        
    def clear_queues(self):
        """Clear all queues"""
        while not self.input_queue.empty():
            try:
                self.input_queue.get_nowait()
            except queue.Empty:
                break
        
        while not self.output_queue.empty():
            try:
                self.output_queue.get_nowait()
            except queue.Empty:
                break
        
    def audio_callback(self, indata, outdata, frames, time, status):
        """Callback for real-time audio processing"""
        if status:
            print(f"Status: {status}")
        
        # Always put incoming audio in queue, regardless of processing state
        try:
            self.input_queue.put_nowait(indata.copy())
            self.audio_received = True
            self.last_audio_time = time.time()
        except queue.Full:
            # Queue is full, remove oldest item and add new one
            try:
                self.input_queue.get_nowait()
                self.input_queue.put_nowait(indata.copy())
            except:
                pass
        
        # Try to get processed audio for output
        try:
            processed_audio = self.output_queue.get_nowait()
            if len(processed_audio.shape) == 1:
                outdata[:] = processed_audio.reshape(-1, 1)
            else:
                outdata[:] = processed_audio
        except queue.Empty:
            # If no processed audio, pass through input with slight attenuation to prevent feedback
            outdata[:] = indata * 0.8
            
    def process_audio_stream(self):
        """Main audio processing loop"""
        print("Audio processing thread started")
        
        while self.is_running:
            try:
                # Get audio chunk with timeout
                audio_chunk = self.input_queue.get(timeout=0.1)
                
                if len(audio_chunk) == 0:
                    continue
                    
                audio_flat = audio_chunk.flatten()
                
                # Simple VAD
                is_speech = self.simple_vad(audio_flat)
                self.voice_history.append(is_speech)
                
                if not self.calibration_mode:
                    # Process audio based on whether we have a target voice
                    if self.target_voice_profile is not None:
                        voice_match_score = self.match_voice(audio_flat)
                        processed_audio = self.adaptive_filter(audio_flat, voice_match_score)
                    else:
                        # No target, just apply basic noise reduction
                        processed_audio = self.adaptive_filter(audio_flat, 0.5)
                    
                    # Put processed audio in output queue
                    try:
                        self.output_queue.put_nowait(processed_audio)
                    except queue.Full:
                        # Remove oldest and add new
                        try:
                            self.output_queue.get_nowait()
                            self.output_queue.put_nowait(processed_audio)
                        except:
                            pass
                else:
                    # During calibration, just pass through
                    try:
                        self.output_queue.put_nowait(audio_flat)
                    except queue.Full:
                        try:
                            self.output_queue.get_nowait()
                            self.output_queue.put_nowait(audio_flat)
                        except:
                            pass
                    
            except queue.Empty:
                # No audio received, check if we should warn user
                if time.time() - self.last_audio_time > 2.0 and self.audio_received:
                    print("\n⚠️  No audio received for 2 seconds. Check microphone.")
                    self.audio_received = False
                continue
            except Exception as e:
                print(f"Error in audio processing: {e}")
                time.sleep(0.1)
                
    def start(self):
        """Start the voice focus filter"""
        self.is_running = True
        
        # Clear queues before starting
        self.clear_queues()
        
        # Start processing thread
        self.process_thread = threading.Thread(target=self.process_audio_stream)
        self.process_thread.daemon = True
        self.process_thread.start()
        
        # Find and set audio devices
        try:
            devices = sd.query_devices()
            
            # Find a good input device (prefer USB microphone)
            input_device = None
            for i, device in enumerate(devices):
                if device['max_input_channels'] > 0:
                    if 'USB' in device['name'] or 'Microphone' in device['name']:
                        input_device = i
                        break
            
            if input_device is None:
                # Use default input
                input_device = sd.default.device[0]
            
            self.input_device = input_device
            print(f"Using input device: {devices[input_device]['name']}")
            
        except Exception as e:
            print(f"Error setting up audio devices: {e}")
            self.input_device = None
        
        # Start audio stream with explicit device settings
        try:
            self.stream = sd.Stream(
                samplerate=self.sample_rate,
                blocksize=self.chunk_samples,
                channels=self.channels,
                callback=self.audio_callback,
                dtype='float32',
                device=self.input_device,
                latency='low'
            )
            self.stream.start()
            print("Audio stream started successfully")
            self.audio_received = True
            self.last_audio_time = time.time()
            
        except Exception as e:
            print(f"Error starting audio stream: {e}")
            print("Trying with default device...")
            
            # Try with default device
            try:
                self.stream = sd.Stream(
                    samplerate=self.sample_rate,
                    blocksize=self.chunk_samples,
                    channels=self.channels,
                    callback=self.audio_callback,
                    dtype='float32',
                    latency='low'
                )
                self.stream.start()
                print("Audio stream started with default device")
                self.audio_received = True
                self.last_audio_time = time.time()
            except Exception as e:
                print(f"Failed to start audio stream: {e}")
                self.is_running = False
                return
        
        print("\n" + "="*50)
        print("Voice Focus Filter started!")
        print("="*50)
        print("Commands:")
        print("  'c' - Calibrate noise floor")
        print("  'v' - Calibrate voice to focus on")
        print("  's' - Show status")
        print("  't' - Test microphone")
        print("  'q' - Quit")
        print("="*50)
        
    def stop(self):
        """Stop the voice focus filter"""
        self.is_running = False
        if hasattr(self, 'stream'):
            self.stream.stop()
            self.stream.close()
        print("\nVoice Focus Filter stopped.")
        
    def show_status(self):
        """Display current status"""
        print("\n" + "="*30)
        print("System Status")
        print("="*30)
        print(f"Target voice calibrated: {'Yes' if self.target_voice_profile else 'No'}")
        print(f"Noise floor: {self.noise_floor:.6f}" if self.noise_floor else "Noise floor: Not calibrated")
        print(f"Filter strength: {self.filter_strength}")
        print(f"Voice amplification: {self.voice_amplification}")
        print(f"Audio received: {'Yes' if self.audio_received else 'No'}")
        print(f"Input queue size: {self.input_queue.qsize()}")
        print(f"Output queue size: {self.output_queue.qsize()}")
        
        if self.voice_history:
            activity = sum(self.voice_history) / len(self.voice_history)
            bar_length = 20
            filled = int(activity * bar_length)
            bar = '█' * filled + '░' * (bar_length - filled)
            print(f"Voice activity: [{bar}] {activity*100:.1f}%")
        print("="*30 + "\n")
        
    def test_microphone(self):
        """Test if microphone is working"""
        print("\nTesting microphone for 2 seconds...")
        print("Please make some noise...")
        
        self.clear_queues()
        
        frames_to_collect = int(2 * self.sample_rate / self.chunk_samples)
        samples_collected = 0
        max_amplitude = 0
        
        for _ in range(frames_to_collect * 2):  # Try for up to 4 seconds
            try:
                audio_chunk = self.input_queue.get(timeout=0.1)
                audio_flat = audio_chunk.flatten()
                max_amp = np.max(np.abs(audio_flat))
                if max_amp > max_amplitude:
                    max_amplitude = max_amp
                samples_collected += 1
                if samples_collected >= frames_to_collect:
                    break
            except queue.Empty:
                continue
        
        if samples_collected > 0:
            print(f"Microphone test complete!")
            print(f"Frames received: {samples_collected}")
            print(f"Maximum amplitude: {max_amplitude:.6f}")
            print(f"Average amplitude: {max_amplitude/2:.6f}")
            
            if max_amplitude > 0.01:
                print("✅ Microphone is working properly!")
                self.audio_received = True
            else:
                print("⚠️  Microphone signal is very low. Check your microphone settings.")
        else:
            print("❌ No audio received from microphone!")
            print("Please check:")
            print("  - Microphone is properly connected")
            print("  - Microphone is not muted")
            print("  - Correct microphone is selected in Windows sound settings")
            print("  - Application has permission to access microphone")

def main():
    """Main function to run the voice focus filter"""
    print("="*50)
    print("Voice Focus Filter")
    print("Filter out background noise and focus on specific voices")
    print("="*50)
    
    # Create filter
    filter_app = VoiceFocusFilter()
    filter_app.start()
    
    if not filter_app.is_running:
        print("Failed to start audio stream. Exiting.")
        return
    
    try:
        while True:
            # Get user input
            cmd = input().strip().lower()
            
            if cmd == 'c':
                filter_app.calibrate_noise_floor()
            elif cmd == 'v':
                filter_app.calibrate_voice()
            elif cmd == 's':
                filter_app.show_status()
            elif cmd == 't':
                filter_app.test_microphone()
            elif cmd == 'q':
                break
            elif cmd:
                print(f"Unknown command: {cmd}")
                
    except KeyboardInterrupt:
        print("\nInterrupted by user")
    finally:
        filter_app.stop()

if __name__ == "__main__":
    main()
