import os
import cv2
import imageio.v2 as imageio
import numpy as np
from PIL import Image

class InferenceEngine():
    def __init__(self, model=None):
        self.model = model
        
    def download_checkpoint(self):
        raise NotImplementedError

    def load_checkpoint(self):
        raise NotImplementedError
    
    def preprocess(self, x):
        raise NotImplementedError

    def deprocess(self, x):
        raise NotImplementedError

    def inference(self, x):
        raise NotImplementedError

    @staticmethod
    def _scale_16_bit(im):
        """Scales 16-bit images to 8 bits, unless their values already fit into 8 bits."""
        if im.dtype.kind == "u" and im.dtype.itemsize == 2 and im.size and im.max() > 255:
            return (im // 256).astype(np.uint8)
        return im

    @staticmethod
    def load_image(image_input, to_grayscale=True):
        """Loads and standardizes an image from a file path, numpy array, or PIL Image.

        16-bit images are scaled to 8 bits.

        Args:
            image_input (str, os.PathLike, np.ndarray, PIL.Image.Image): Input image or path to image.
            to_grayscale (bool, optional): Whether to convert the image to 1-channel grayscale. Defaults to True.

        Returns:
            np.ndarray: Processed image array (2D uint8 if to_grayscale=True, or 3D uint8 BGR if False).
        """
        if image_input is None:
            raise ValueError("No image input provided. Expected a file path, numpy array, or PIL Image.")
        if isinstance(image_input, np.ndarray):
            image_input = InferenceEngine._scale_16_bit(image_input)

        if isinstance(image_input, (str, os.PathLike)):
            if not os.path.exists(image_input):
                raise FileNotFoundError(f"Image file not found: {image_input}")
            try:
                im = np.asarray(imageio.imread(str(image_input)))
            except Exception as exc:
                raise ValueError(f"Failed to read image from path: {image_input}") from exc
            if im is None or im.size == 0:
                raise ValueError(f"Failed to read image from path: {image_input}")
            im = InferenceEngine._scale_16_bit(im)
            if im.dtype != np.uint8:
                if np.issubdtype(im.dtype, np.floating) and im.max() <= 1.0:
                    im = (im * 255).astype(np.uint8)
                else:
                    im = np.clip(im, 0, 255).astype(np.uint8)
            if to_grayscale:
                if im.ndim == 2:
                    return im
                elif im.ndim == 3:
                    if im.shape[2] == 1:
                        return im.squeeze(axis=-1)
                    elif im.shape[2] == 3:
                        return cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)
                    elif im.shape[2] == 4:
                        return cv2.cvtColor(im, cv2.COLOR_RGBA2GRAY)
                    else:
                        raise ValueError(f"Unsupported number of channels in image array: {im.shape[2]}")
                else:
                    raise ValueError(f"Unsupported array dimensions: {im.ndim}")
            else:
                if im.ndim == 2:
                    return cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
                elif im.ndim == 3:
                    if im.shape[2] == 1:
                        return cv2.cvtColor(im.squeeze(axis=-1), cv2.COLOR_GRAY2BGR)
                    elif im.shape[2] == 3:
                        return cv2.cvtColor(im, cv2.COLOR_RGB2BGR)
                    elif im.shape[2] == 4:
                        return cv2.cvtColor(im, cv2.COLOR_RGBA2BGR)
                    else:
                        raise ValueError(f"Unsupported number of channels in image array: {im.shape[2]}")
                else:
                    raise ValueError(f"Unsupported array dimensions: {im.ndim}")
        elif isinstance(image_input, np.ndarray):
            im = image_input.copy()
            if np.issubdtype(im.dtype, np.floating) and im.max() <= 1.0:
                im = (im * 255).astype(np.uint8)
            elif im.dtype != np.uint8:
                im = im.astype(np.uint8)

            if to_grayscale:
                if im.ndim == 2:
                    return im
                elif im.ndim == 3:
                    if im.shape[2] == 1:
                        return im.squeeze(axis=-1)
                    elif im.shape[2] == 3:
                        return cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
                    elif im.shape[2] == 4:
                        return cv2.cvtColor(im, cv2.COLOR_BGRA2GRAY)
                    else:
                        raise ValueError(f"Unsupported number of channels in image array: {im.shape[2]}")
                else:
                    raise ValueError(f"Unsupported array dimensions: {im.ndim}")
            else:
                if im.ndim == 2:
                    return cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
                elif im.ndim == 3:
                    if im.shape[2] == 1:
                        return cv2.cvtColor(im.squeeze(axis=-1), cv2.COLOR_GRAY2BGR)
                    elif im.shape[2] in (3, 4):
                        return im
                    else:
                        raise ValueError(f"Unsupported number of channels in image array: {im.shape[2]}")
                else:
                    raise ValueError(f"Unsupported array dimensions: {im.ndim}")
        elif isinstance(image_input, Image.Image):
            # older Pillow versions open 16-bit PNG files in mode "I"
            if image_input.mode.startswith("I;16") or (image_input.mode == "I" and image_input.format == "PNG"):
                im = np.array(image_input).astype(np.uint16)
                image_input = Image.fromarray(InferenceEngine._scale_16_bit(im).astype(np.uint8))
            if to_grayscale:
                return np.array(image_input.convert('L'))
            else:
                rgb_arr = np.array(image_input.convert('RGB'))
                return cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2BGR)
        else:
            raise TypeError(
                f"Expected image file path (str), numpy array (np.ndarray), or PIL Image, got {type(image_input)}"
            )

    @staticmethod
    def load_video_frames(video_path):
        """Reads all frames from a video file using decord (if installed), imageio, or OpenCV fallback.

        Args:
            video_path (str, os.PathLike): Path to the video file.

        Returns:
            list[np.ndarray]: List of video frames as numpy arrays (RGB uint8 when loaded via decord/imageio).
        """
        video_path = str(video_path)
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Video file not found: {video_path}")

        # 1. Prefer decord when available for fastest video decoding
        try:
            import decord
            vr = decord.VideoReader(video_path)
            return [vr[i].asnumpy() for i in range(len(vr))]
        except ImportError:
            pass
        except Exception:
            pass

        # 2. Use imageio as the default backend
        try:
            reader = imageio.get_reader(video_path)
            try:
                return [np.asarray(frame) for frame in reader]
            finally:
                reader.close()
        except Exception:
            pass

        # 3. Fallback to OpenCV if neither decord nor imageio can decode the file
        vid_obj = cv2.VideoCapture(video_path)
        frames = []
        try:
            while True:
                success, frame = vid_obj.read()
                if not success or frame is None:
                    break
                frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        finally:
            vid_obj.release()
        return frames

    @staticmethod
    def save_image(save_path, image):
        """Saves an image array to disk using imageio.

        Args:
            save_path (str, os.PathLike): Destination file path.
            image (np.ndarray): Image array to write.
        """
        arr = np.asarray(image)
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        imageio.imwrite(str(save_path), arr)

    def __repr__(self):
        return str(self.model) if self.model is not None else super().__repr__()
