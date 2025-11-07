# from argparse import ArgumentParser

# from mmseg.apis import inference_segmentor, init_segmentor, show_result_pyplot
# from mmseg.core.evaluation import get_palette


# def main():
#     parser = ArgumentParser()
#     parser.add_argument('img', help='Image file')
#     parser.add_argument('config', help='Config file')
#     parser.add_argument('checkpoint', help='Checkpoint file')
#     parser.add_argument(
#         '--device', default='cuda:0', help='Device used for inference')
#     parser.add_argument(
#         '--palette',
#         default='cityscapes',
#         help='Color palette used for segmentation map')

    
#     args = parser.parse_args()

#     # build the model from a config file and a checkpoint file
#     model = init_segmentor(args.config, args.checkpoint, device=args.device)
#     # test a single image
#     result = inference_segmentor(model, args.img)
#     # show the results
#     show_result_pyplot(model, args.img, result, get_palette(args.palette) )


# if __name__ == '__main__':
#     main()

from argparse import ArgumentParser
import matplotlib.pyplot as plt  # 新增：导入matplotlib用于手动保存

from mmseg.apis import inference_segmentor, init_segmentor, show_result_pyplot
from mmseg.core.evaluation import get_palette


def main():
    parser = ArgumentParser()
    parser.add_argument('img', help='Image file')
    parser.add_argument('config', help='Config file')
    parser.add_argument('checkpoint', help='Checkpoint file')
    parser.add_argument(
        '--device', default='cuda:0', help='Device used for inference')
    parser.add_argument(
        '--palette',
        default='cityscapes',
        help='Color palette used for segmentation map')
    parser.add_argument(
        '--out-file', 
        default=None,
        help='Path to save the segmentation result image (e.g., demo/result.png)')
    
    args = parser.parse_args()

    # 初始化模型
    model = init_segmentor(args.config, args.checkpoint, device=args.device)
    # 推理得到结果
    result = inference_segmentor(model, args.img)
    # 显示结果（不自动关闭图像）
    show_result_pyplot(model, args.img, result, get_palette(args.palette))
    
    # 手动保存图像（如果指定了--out-file）
    if args.out_file is not None:
        plt.savefig(args.out_file)  # 保存到指定路径
        print(f"结果已保存至：{args.out_file}")
    plt.close()  # 关闭图像，避免内存占用


if __name__ == '__main__':
    main()
