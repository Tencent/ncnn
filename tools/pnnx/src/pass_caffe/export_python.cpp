// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "pass_caffe.h"

namespace pnnx {

// clang-format off
// *INDENT-OFF*

static void export_argsort(FILE* pyfp)
{
    fputs(R"PY(    @staticmethod
    def _argsort(input, descending=False):
        try:
            return torch.argsort(input, descending=descending, stable=True)
        except TypeError:
            # preserve ties and nan ordering on older torch versions
            values = input.detach().cpu().numpy()
            if descending:
                indices = values.size - 1 - np.argsort(values[::-1], kind='stable')[::-1]
            else:
                indices = np.argsort(values, kind='stable')
            return torch.from_numpy(indices.copy()).to(input.device)

)PY", pyfp);
}

static void export_power(FILE* pyfp)
{
    fputs(R"PY(    @staticmethod
    def Power(input, power, scale, shift):
        return torch.pow(shift + scale * input, power)

)PY", pyfp);
}

static void export_argmax(FILE* pyfp)
{
    fputs(R"PY(    @staticmethod
    def ArgMax(input, top_k, mode, shape):
        values = input.reshape(-1)
        # caffe sorts (value, index) pairs descending, including index ties
        # stable sorting of the reversed input gives the same larger-index rule
        reversed_order = caffe._argsort(values.flip(0), descending=True)[:top_k]
        indices = values.numel() - 1 - reversed_order
        if mode == 0:
            output = indices.to(input.dtype)
        elif mode == 1:
            output = values[indices]
        else:
            output = torch.cat((indices.to(input.dtype), values[indices]))
        return output.reshape(shape)

)PY", pyfp);
}

static void export_priorbox(FILE* pyfp)
{
    fputs(R"PY(    @staticmethod
    def PriorBox(feature, image, min_sizes, max_sizes, aspect_ratios, variance, clip, image_h, image_w, step_h, step_w, offset):
        height, width = feature.shape[-2:]
        box_sizes = []
        for i, size in enumerate(min_sizes):
            box_sizes.append((size, size))
            if max_sizes:
                side = (size * max_sizes[i]) ** 0.5
                box_sizes.append((side, side))
            for ratio in aspect_ratios:
                box_sizes.append((size * ratio ** 0.5, size / ratio ** 0.5))
        sizes = feature.new_tensor(box_sizes)
        yy = torch.arange(height, dtype=feature.dtype, device=feature.device).reshape(-1, 1).expand(height, width)
        xx = torch.arange(width, dtype=feature.dtype, device=feature.device).reshape(1, -1).expand(height, width)
        centers = torch.stack(((xx + offset) * step_w, (yy + offset) * step_h), dim=-1).unsqueeze(-2)
        boxes = torch.cat((centers - sizes * 0.5, centers + sizes * 0.5), dim=-1)
        boxes = boxes / feature.new_tensor((image_w, image_h, image_w, image_h))
        if clip:
            boxes = boxes.clamp(0, 1)
        boxes = boxes.reshape(-1)
        variances = feature.new_tensor(variance).repeat(boxes.numel() // 4)
        return torch.stack((boxes, variances), dim=0).unsqueeze(0)

)PY", pyfp);
}

static void export_detectionoutput(FILE* pyfp)
{
    fputs(R"PY(    @staticmethod
    def DetectionOutput(location, confidence, priorbox, num_classes, nms_threshold, top_k, keep_top_k, confidence_threshold):
        location = location.reshape(1, -1, 4)
        confidence = confidence.reshape(1, -1, num_classes)
        prior, variance = priorbox.reshape(2, -1, 4)
        prior_size = prior[:, 2:] - prior[:, :2]
        prior_center = (prior[:, 2:] + prior[:, :2]) * 0.5
        center = variance[:, :2] * location[0, :, :2] * prior_size + prior_center
        size = torch.exp(variance[:, 2:] * location[0, :, 2:]) * prior_size
        boxes = torch.cat((center - size * 0.5, center + size * 0.5), dim=1)
        detections = []
        for label in range(1, num_classes):
            scores = confidence[0, :, label]
            indices = torch.nonzero(scores > confidence_threshold, as_tuple=False).flatten()
            indices = indices[caffe._argsort(scores[indices], descending=True)]
            if top_k >= 0:
                indices = indices[:top_k]
            kept = []
            while indices.numel():
                index = indices[0]
                kept.append(index)
                rest = indices[1:]
                lower = torch.maximum(boxes[index, :2], boxes[rest, :2])
                upper = torch.minimum(boxes[index, 2:], boxes[rest, 2:])
                intersection = (upper - lower).clamp(min=0).prod(dim=1)
                area = (boxes[index, 2:] - boxes[index, :2]).prod()
                areas = (boxes[rest, 2:] - boxes[rest, :2]).prod(dim=1)
                union = area + areas - intersection
                overlap = torch.where(union > 0, intersection / union, torch.zeros_like(union))
                indices = rest[overlap <= nms_threshold]
            if kept:
                selected = torch.stack(kept)
                rows = torch.cat((boxes.new_zeros((len(kept), 1)), boxes.new_full((len(kept), 1), label), scores[selected, None], boxes[selected]), dim=1)
                detections.append(rows)
        if not detections:
            output = boxes.new_full((1, 1, 1, 7), -1)
            output[0, 0, 0, 0] = 0
            return output
        output = torch.cat(detections)
        if keep_top_k >= 0 and output.shape[0] > keep_top_k:
            order = caffe._argsort(output[:, 2], descending=True)[:keep_top_k]
            output = output[order]
            output = output[caffe._argsort(output[:, 1])]
        if output.shape[0] == 0:
            output = boxes.new_full((1, 7), -1)
            output[0, 0] = 0
        return output.reshape(1, 1, -1, 7)

)PY", pyfp);
}

static void export_roi(FILE* pyfp)
{
    fputs(R"PY(    @staticmethod
    def _roi_pool(feature, roi, pooled_h, pooled_w, spatial_scale, mode, output_dim=0):
        import math
        if feature.shape[0] != 1 or roi.numel() != 5 or float(roi[0]) != 0:
            raise ValueError('Caffe ROI operators require a single image and ROI batch index 0')
        def nearest(value):
            return math.floor(value + 0.5) if value >= 0 else math.ceil(value - 0.5)
        x1, y1, x2, y2 = [float(v) for v in roi[1:]]
        if mode == 'max':
            x1, y1, x2, y2 = [nearest(v * spatial_scale) for v in (x1, y1, x2, y2)]
            roi_w, roi_h = max(x2 - x1 + 1, 1), max(y2 - y1 + 1, 1)
        elif mode == 'position':
            x1, y1 = nearest(x1) * spatial_scale, nearest(y1) * spatial_scale
            x2, y2 = (nearest(x2) + 1) * spatial_scale, (nearest(y2) + 1) * spatial_scale
            roi_w, roi_h = max(x2 - x1, 0.1), max(y2 - y1, 0.1)
        else:
            x1, y1, x2, y2 = [v * spatial_scale for v in (x1, y1, x2, y2)]
            roi_w, roi_h = max(x2 - x1, 1), max(y2 - y1, 1)
        channels = output_dim if mode == 'position' else feature.shape[1]
        height, width = feature.shape[-2:]
        result = feature.new_zeros((channels, pooled_h, pooled_w))
        bin_h, bin_w = roi_h / pooled_h, roi_w / pooled_w
        for ph in range(pooled_h):
            for pw in range(pooled_w):
                if mode == 'align':
                    hs, ws = max(0., min(y1 + ph * bin_h, height)), max(0., min(x1 + pw * bin_w, width))
                    he, we = max(0., min(y1 + (ph + 1) * bin_h, height)), max(0., min(x1 + (pw + 1) * bin_w, width))
                    gh, gw = math.ceil(he - hs), math.ceil(we - ws)
                    if gh <= 0 or gw <= 0:
                        continue
                    for iy in range(gh):
                        y = max(0., min(hs + (iy + 0.5) * bin_h / gh, height - 1))
                        yl, yh = int(y), min(int(y) + 1, height - 1)
                        for ix in range(gw):
                            x = max(0., min(ws + (ix + 0.5) * bin_w / gw, width - 1))
                            xl, xh = int(x), min(int(x) + 1, width - 1)
                            dy, dx = y - yl, x - xl
                            result[:, ph, pw] += (1 - dy) * ((1 - dx) * feature[0, :, yl, xl] + dx * feature[0, :, yl, xh]) + dy * ((1 - dx) * feature[0, :, yh, xl] + dx * feature[0, :, yh, xh])
                    result[:, ph, pw] /= gh * gw
                    continue
                if mode == 'max':
                    hs, ws = y1 + math.floor(ph * bin_h), x1 + math.floor(pw * bin_w)
                    he, we = y1 + math.ceil((ph + 1) * bin_h), x1 + math.ceil((pw + 1) * bin_w)
                else:
                    hs, ws = math.floor(y1 + ph * bin_h), math.floor(x1 + pw * bin_w)
                    he, we = math.ceil(y1 + (ph + 1) * bin_h), math.ceil(x1 + (pw + 1) * bin_w)
                hs, he = max(0, min(hs, height)), max(0, min(he, height))
                ws, we = max(0, min(ws, width)), max(0, min(we, width))
                if he <= hs or we <= ws:
                    continue
                if mode == 'max':
                    result[:, ph, pw] = feature[0, :, hs:he, ws:we].amax(dim=(-2, -1))
                else:
                    indices = (torch.arange(channels, device=feature.device) * pooled_h + ph) * pooled_w + pw
                    result[:, ph, pw] = feature[0, indices, hs:he, ws:we].mean(dim=(-2, -1))
        return result

    @staticmethod
    def ROIPooling(feature, rois, pooled_h, pooled_w, spatial_scale):
        return torch.stack([caffe._roi_pool(feature, roi, pooled_h, pooled_w, spatial_scale, 'max')
                            for roi in rois.reshape(-1, 5)])

    @staticmethod
    def PSROIPooling(feature, rois, pooled_h, pooled_w, spatial_scale, output_dim):
        return torch.stack([caffe._roi_pool(feature, roi, pooled_h, pooled_w, spatial_scale, 'position', output_dim)
                            for roi in rois.reshape(-1, 5)])

    @staticmethod
    def ROIAlign(feature, rois, pooled_h, pooled_w, spatial_scale):
        return torch.stack([caffe._roi_pool(feature, roi, pooled_h, pooled_w, spatial_scale, 'align')
                            for roi in rois.reshape(-1, 5)])


)PY", pyfp);
}

static void export_proposal(FILE* pyfp)
{
    fputs(R"PY(    @staticmethod
    def Proposal(scores, deltas, im_info, feat_stride, return_scores):
        import math
        height, width = scores.shape[-2:]
        im_h, im_w, im_scale = [float(v) for v in im_info.reshape(-1)]
        if im_h <= 0 or im_w <= 0 or im_scale <= 0:
            raise ValueError('Caffe Proposal requires positive image height, width and scale')
        sizes = []
        for ratio in (0.5, 1., 2.):
            rw = math.floor(16 / math.sqrt(ratio) + 0.5)
            rh = math.floor(rw * ratio + 0.5)
            for scale in (8., 16., 32.):
                sizes.append((rw * scale, rh * scale))
        sizes = scores.new_tensor(sizes).reshape(9, 1, 1, 2)
        yy = torch.arange(height, dtype=scores.dtype, device=scores.device).reshape(-1, 1).expand(height, width)
        xx = torch.arange(width, dtype=scores.dtype, device=scores.device).reshape(1, -1).expand(height, width)
        centers = torch.stack((8 + xx * feat_stride, 8 + yy * feat_stride), dim=-1)
        deltas = deltas.reshape(9, 4, height, width).permute(0, 2, 3, 1)
        centers = centers + deltas[..., :2] * sizes
        sizes = torch.exp(deltas[..., 2:]) * sizes
        boxes = torch.cat((centers - sizes * 0.5, centers + sizes * 0.5), dim=-1).reshape(-1, 4)
        boxes[:, 0::2] = boxes[:, 0::2].clamp(0, im_w - 1)
        boxes[:, 1::2] = boxes[:, 1::2].clamp(0, im_h - 1)
        scores = scores[0, 9:].reshape(-1)
        keep = ((boxes[:, 2:] - boxes[:, :2] + 1) >= 16 * im_scale).all(dim=1)
        boxes, scores = boxes[keep], scores[keep]
        order = caffe._argsort(scores, descending=True)[:6000]
        kept = []
        while order.numel() and len(kept) < 300:
            index = order[0]
            kept.append(index)
            rest = order[1:]
            lower = torch.maximum(boxes[index, :2], boxes[rest, :2])
            upper = torch.minimum(boxes[index, 2:], boxes[rest, 2:])
            intersection = (upper - lower + 1).clamp(min=0).prod(dim=1)
            area = (boxes[index, 2:] - boxes[index, :2] + 1).prod()
            areas = (boxes[rest, 2:] - boxes[rest, :2] + 1).prod(dim=1)
            order = rest[intersection / (area + areas - intersection) <= 0.7]
        indices = torch.stack(kept) if kept else torch.empty(0, dtype=torch.long, device=boxes.device)
        rois = torch.cat((boxes.new_zeros((indices.numel(), 1)), boxes[indices]), dim=1)
        if return_scores:
            return rois, scores[indices, None]
        return rois

)PY", pyfp);
}

static void export_yolo(FILE* pyfp)
{
    fputs(R"PY(    @staticmethod
    def _yolo(heads, num_classes, num_box, confidence_threshold, nms_threshold, biases, mask=None, anchors_scale=None):
        all_boxes, all_scores, all_labels, all_areas = [], [], [], []
        for head_index, head in enumerate(heads):
            height, width = head.shape[-2:]
            values = head.reshape(num_box, num_classes + 5, height, width).permute(0, 2, 3, 1)
            yy = torch.arange(height, dtype=head.dtype, device=head.device).reshape(-1, 1).expand(height, width)
            xx = torch.arange(width, dtype=head.dtype, device=head.device).reshape(1, -1).expand(height, width)
            grid = torch.stack((xx, yy), dim=-1)
            centers = (values[..., :2].sigmoid() + grid) / head.new_tensor((width, height))
            anchors = head.new_tensor(biases).reshape(-1, 2)
            if mask is None:
                sizes = values[..., 2:4].exp() * anchors.reshape(num_box, 1, 1, 2) / head.new_tensor((width, height))
                class_scores, labels = values[..., 5:].softmax(dim=-1).max(dim=-1)
                scores = values[..., 4].sigmoid() * class_scores
            else:
                indices = torch.tensor(mask[head_index * num_box:(head_index + 1) * num_box], dtype=torch.long, device=head.device)
                anchors = anchors[indices].reshape(num_box, 1, 1, 2)
                net_shape = (head.new_tensor(anchors_scale[head_index]) * head.new_tensor((width, height))).trunc()
                sizes = values[..., 2:4].exp() * anchors / net_shape
                class_scores, labels = values[..., 5:].max(dim=-1)
                # preserve the historical ncnn / Caffe deployment-layer formula
                scores = 1 / (1 + torch.exp(-values[..., 4]) * (1 + torch.exp(-class_scores)))
            boxes = torch.cat((centers - sizes * 0.5, centers + sizes * 0.5), dim=-1)
            areas = sizes.prod(dim=-1) if mask is not None else (boxes[..., 2:] - boxes[..., :2]).prod(dim=-1)
            keep = scores >= confidence_threshold
            all_boxes.append(boxes[keep])
            all_scores.append(scores[keep])
            all_labels.append(labels[keep] + 1)
            all_areas.append(areas[keep])
        boxes, scores = torch.cat(all_boxes), torch.cat(all_scores)
        labels, areas = torch.cat(all_labels), torch.cat(all_areas)
        order = caffe._argsort(scores, descending=True)
        kept = []
        while order.numel():
            index = order[0]
            kept.append(index)
            rest = order[1:]
            lower = torch.maximum(boxes[index, :2], boxes[rest, :2])
            upper = torch.minimum(boxes[index, 2:], boxes[rest, 2:])
            intersection = (upper - lower).clamp(min=0).prod(dim=-1)
            union = areas[index] + areas[rest] - intersection
            # these legacy layers suppress boxes across classes
            if mask is None:
                # keep the v2 division comparison for positive areas
                safe_union = torch.where(union == 0, torch.ones_like(union), union)
                suppress = (union != 0) & (intersection / safe_union > nms_threshold)
            else:
                suppress = intersection > nms_threshold * union
            order = rest[~suppress]
        indices = torch.stack(kept) if kept else torch.empty(0, dtype=torch.long, device=boxes.device)
        return torch.cat((labels[indices, None].to(boxes.dtype), scores[indices, None], boxes[indices]), dim=1)

    @staticmethod
    def YoloDetectionOutput(*heads, num_classes, num_box, confidence_threshold, nms_threshold, biases):
        return caffe._yolo(heads, num_classes, num_box, confidence_threshold, nms_threshold, biases)

    @staticmethod
    def Yolov3DetectionOutput(*heads, num_classes, num_box, confidence_threshold, nms_threshold, biases, mask, anchors_scale):
        return caffe._yolo(heads, num_classes, num_box, confidence_threshold, nms_threshold, biases, mask, anchors_scale)

)PY", pyfp);
}

// clang-format on

typedef void (*CaffePythonHelper)(FILE*);

static const std::map<std::string, CaffePythonHelper> caffe_python_helpers = {
    {"caffe.ArgMax", export_argmax},
    {"caffe.DetectionOutput", export_detectionoutput},
    {"caffe.PSROIPooling", export_roi},
    {"caffe.Power", export_power},
    {"caffe.PriorBox", export_priorbox},
    {"caffe.Proposal", export_proposal},
    {"caffe.ROIAlign", export_roi},
    {"caffe.ROIPooling", export_roi},
    {"caffe.YoloDetectionOutput", export_yolo},
    {"caffe.Yolov3DetectionOutput", export_yolo}};

int prepare_caffe_export(const Graph& graph, bool& export_onnx)
{
    for (const Operator* op : graph.ops)
    {
        if (op->type.compare(0, 6, "caffe.") != 0)
            continue;

        if (caffe_python_helpers.count(op->type))
        {
            export_onnx = false;
            continue;
        }

        fprintf(stderr, "caffe layer %s (%s): operator was not converted by level2\n", op->name.c_str(), op->type.c_str());
        return -1;
    }

    if (!export_onnx)
        fprintf(stderr, "Caffe extension operators are not supported by ONNX export, skip saving onnx\n");

    return 0;
}

void export_caffe_python(const Graph& graph, FILE* pyfp)
{
    std::set<CaffePythonHelper> exported;
    for (const Operator* op : graph.ops)
    {
        auto it = caffe_python_helpers.find(op->type);
        if (it == caffe_python_helpers.end())
            continue;

        if (exported.empty())
            fprintf(pyfp, "class caffe:\n");

        CaffePythonHelper helper = it->second;
        if (helper == export_argmax || helper == export_detectionoutput || helper == export_proposal || helper == export_yolo)
        {
            if (exported.insert(export_argsort).second)
                export_argsort(pyfp);
        }
        if (exported.insert(helper).second)
            helper(pyfp);
    }
}

// *INDENT-ON*

} // namespace pnnx
