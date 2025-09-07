'''
替换为自定义算子算法
'''

import onnx

def merge_swish(model):
    dict_sm = {}
    dict_mul = {}

    got_swish = False

    for node_id, node in enumerate(model.graph.node):
        #print(node_id, ", name:", node.name, ", input:", node.input, ", output:", node.output,  \
        #         ", op:", node.op_type, ', len(input):', len(node.input))

        if node.op_type == 'Sigmoid':
            dict_sm['input'] = node.input
            dict_sm['output'] = node.output
            dict_sm['id'] = node_id

        if node.op_type == 'Mul':
            if len(dict_sm) > 0 and node.input[0] == dict_sm['input'][0] and node.input[1] == dict_sm['output'][0]:
                dict_mul['input'] = node.input
                dict_mul['output'] = node.output
                dict_mul['id'] = node_id

                # print('got swish pair: {} {}'.format(dict_sm['input'], dict_sm['output']))
                # print('got swish pair: {} {}'.format(dict_mul['input'], dict_mul['output']))

                got_swish = True

                old_node = model.graph.node[dict_sm['id']]
                model.graph.node.remove(old_node)

                swish_node = onnx.helper.make_node(
                                        name = '',
                                        op_type='Swish',
                                        inputs=dict_sm['input'],
                                        outputs=dict_mul['output'],
                                        domain='ai.onnx.contrib',
                                        )

                model.graph.node.insert(dict_sm['id'], swish_node)

                old_node = model.graph.node[dict_mul['id']]
                model.graph.node.remove(old_node)

                dict_sm = {}
                dict_mul = {}
            else:
                dict_sm = {}

    if got_swish == True:
        op_set = model.opset_import.add()
        op_set.domain = 'ai.onnx.contrib'
        op_set.version = 1

def merge_global_average_pool_squeeze(model):
    dict_gap = {}
    dict_squeeze = {}

    got_gap_squeeze = False

    for node_id, node in enumerate(model.graph.node):
        if node.op_type == 'GlobalAveragePool':
            dict_gap['input'] = node.input
            dict_gap['output'] = node.output
            dict_gap['id'] = node_id

        if node.op_type == 'Squeeze':
            if len(dict_gap) > 0 and node.input[0] == dict_gap['output'][0]:
                dict_squeeze['input'] = node.input
                dict_squeeze['output'] = node.output
                dict_squeeze['id'] = node_id

                # print('got GlobalAveragePool and Squeeze pair: {} {}'.format(dict_gap['input'], dict_gap['output']))
                # print('got GlobalAveragePool and Squeeze pair: {} {}'.format(dict_squeeze['input'], dict_squeeze['output']))

                got_gap_squeeze = True

                # 移除旧的节点
                old_gap_node = model.graph.node[dict_gap['id']]
                old_squeeze_node = model.graph.node[dict_squeeze['id']]
                model.graph.node.remove(old_gap_node)
                model.graph.node.remove(old_squeeze_node)

                # 创建新的节点
                gap_squeeze_node = onnx.helper.make_node(
                                        name = '',
                                        op_type='GlobalAveragePoolSqueeze',
                                        inputs=dict_gap['input'],
                                        outputs=dict_squeeze['output'],
                                        # kwargs = {'axes': [2, 3], 'keepdims': 0},
                                        domain='ai.onnx.contrib',
                                        )

                # 插入新的节点
                model.graph.node.insert(dict_gap['id'], gap_squeeze_node)

                dict_gap = {}
                dict_squeeze = {}
            else:
                print('clear GlobalAveragePool')
                dict_gap = {}

    if got_gap_squeeze:
        op_set = model.opset_import.add()
        op_set.domain = 'ai.onnx.contrib'
        op_set.version = 1

# def merge_reshape_conv(model):
#     dict_reshape = {}
#     dict_conv = {}
#
#     got_reshape_conv = False
#     model_nodes = list(model.graph.node)
#     for node_id, node in enumerate(model.graph.node):
#         if node.op_type == 'Reshape' and "se_reduce" in node.name:
#             dict_reshape['input'] = node.input
#             dict_reshape['output'] = node.output
#             dict_reshape['id'] = node_id
#
#         if node.op_type == 'Conv':
#             if len(dict_reshape) > 0 and node.input[0] == dict_reshape['output'][0]:
#                 dict_conv['input'] = node.input
#                 dict_conv['output'] = node.output
#                 dict_conv['id'] = node_id
#
#                 print('got Reshape and Conv pair: {} {}'.format(dict_reshape['input'], dict_reshape['output']))
#                 print('got Reshape and Conv pair: {} {}'.format(dict_conv['input'], dict_conv['output']))
#
#                 got_reshape_conv = True
#
#                 # 移除旧的节点
#                 old_reshape_node = model.graph.node[dict_reshape['id']]
#                 model.graph.node.remove(old_reshape_node)
#
#                 old_conv_node = model.graph.node[dict_conv['id']]
#                 model.graph.node.remove(old_conv_node)
#
#                 # 创建新的节点，确保输出名称唯一
#                 # unique_output_name = dict_conv['output'][0] + '_unique'
#                 reshape_conv_node = onnx.helper.make_node(
#                                         name = '',
#                                         op_type='ReshapeConv',
#                                         inputs=list(dict_reshape['input']) + [dict_conv['input'][1], dict_conv['input'][2]],
#                                         # outputs=[unique_output_name],
#                                         outputs=dict_conv['output'],
#                                         domain='ai.onnx.contrib',
#                                         )
#
#                 # # 更新后续节点输入
#                 # for next_node in model.graph.node:
#                 #     for i, input_name in enumerate(next_node.input):
#                 #         if input_name == dict_conv['output'][0]:
#                 #             next_node.input[i] = unique_output_name
#
#                 # 插入新的节点
#                 model.graph.node.insert(dict_reshape['id'], reshape_conv_node)
#
#                 dict_reshape = {}
#                 dict_conv = {}
#             else:
#                 print('clear Reshape')
#                 dict_reshape = {}
#
#     if got_reshape_conv:
#         op_set = model.opset_import.add()
#         op_set.domain = 'ai.onnx.contrib'
#         op_set.version = 1

def merge_normalization(model):
    dict_add = {}
    dict_mul = {}

    got_normalization = False

    for node_id, node in enumerate(model.graph.node):
        if node.op_type == 'Add':
            dict_add['input'] = node.input
            dict_add['output'] = node.output
            dict_add['id'] = node_id

        if node.op_type == 'Mul':
            if len(dict_add) > 0 and node.input[0] == dict_add['output'][0]:
                dict_mul['input'] = node.input
                dict_mul['output'] = node.output
                dict_mul['id'] = node_id

                got_normalization = True

                # 移除旧的节点
                old_add_node = model.graph.node[dict_add['id']]
                old_mul_node = model.graph.node[dict_mul['id']]
                model.graph.node.remove(old_add_node)
                model.graph.node.remove(old_mul_node)

                # 获取常量
                sub_initializer = None
                div_initializer = None
                for initializer in model.graph.initializer:
                    if initializer.name == dict_add['input'][1]:
                        sub_initializer = initializer
                    if initializer.name == dict_mul['input'][1]:
                        div_initializer = initializer

                # 创建新的节点
                normalization_node = onnx.helper.make_node(
                    name='',
                    op_type='Normalization',
                    inputs=[dict_add['input'][0], sub_initializer.name, div_initializer.name],
                    outputs=dict_mul['output'],
                    domain='ai.onnx.contrib',
                )

                # 插入新的节点
                model.graph.node.insert(dict_add['id'], normalization_node)

                dict_add = {}
                dict_mul = {}
            else:
                dict_add = {}

    if got_normalization:
        op_set = model.opset_import.add()
        op_set.domain = 'ai.onnx.contrib'
        op_set.version = 1