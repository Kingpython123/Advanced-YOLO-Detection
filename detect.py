'''Inference Script: Single image, batch, or video stream detection'''
import argparse
import cv2
import torch
import numpy as np
from pathlib import Path
from models import build_model


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights', type=str, required=True)
    parser.add_argument('--source', type=str, required=True)
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--conf', type=float, default=0.25)
    parser.add_argument('--iou', type=float, default=0.45)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--save', action='store_true')
    parser.add_argument('--show', action='store_true')
    parser.add_argument('--save-txt', action='store_true')
    parser.add_argument('--project', default='runs/detect')
    parser.add_argument('--name', default='exp')
    return parser.parse_args()


def preprocess(img, imgsz=640, stride=32):
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h0, w0 = img.shape[:2]
    r = imgsz / max(h0, w0)
    if r != 1:
        img = cv2.resize(img, (int(w0 * r), int(h0 * r)),
                         interpolation=cv2.INTER_LINEAR)
    h, w = img.shape[:2]
    dw, dh = imgsz - w, imgsz - h
    top, bottom = dh // 2, dh - dh // 2
    left, right = dw // 2, dw - dw // 2
    img = cv2.copyMakeBorder(img, top, bottom, left, right,
                             cv2.BORDER_CONSTANT, value=(114, 114, 114))
    img = img.transpose(2, 0, 1)[np.newaxis, ...]
    img = torch.from_numpy(img).float() / 255.0
    return img, (h0, w0), (r, (left, top))


def postprocess(preds, orig_shape, ratio_pad, conf_thres=0.25, iou_thres=0.45):
    # Placeholder: real implementation applies NMS and scales boxes
    detections = []
    return detections


def load_source(source):
    if source.isdigit() or source.startswith('rtsp'):
        return cv2.VideoCapture(int(source) if source.isdigit() else source)
    return None


def main():
    args = parse_args()
    model = build_model(nc=80, device=args.device)
    ckpt = torch.load(args.weights, map_location=args.device)
    model.load_state_dict(ckpt['model'] if 'model' in ckpt else ckpt)
    model.eval()

    source_path = Path(args.source)
    if source_path.is_file() and source_path.suffix in ['.jpg', '.png', '.jpeg']:
        img = cv2.imread(str(source_path))
        tensor, orig_shape, ratio_pad = preprocess(img, args.imgsz)
        tensor = tensor.to(args.device)
        with torch.no_grad():
            preds = model(tensor)
        dets = postprocess(preds, orig_shape, ratio_pad, args.conf, args.iou)
        print(f'Detected {len(dets)} objects')
        # Draw and save/show would go here

    elif source_path.is_file() and source_path.suffix in ['.mp4', '.avi']:
        cap = cv2.VideoCapture(str(source_path))
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            tensor, orig_shape, ratio_pad = preprocess(frame, args.imgsz)
            tensor = tensor.to(args.device)
            with torch.no_grad():
                preds = model(tensor)
    else:
        cap = load_source(args.source)
        if cap is None:
            print(f'Source {args.source} not recognized')


if __name__ == '__main__':
    main()
