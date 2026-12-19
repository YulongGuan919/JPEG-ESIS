from common.huffman import huffman_to_num, num_to_huffman


def dc_bit_encode(rle_tuple, codelen=None):
    # 完成DC系数的编码，元组的第一个元素为码长，第二个元素为DC系数的huffman编码
    huffman_code = num_to_huffman(rle_tuple[1])
    size = len(huffman_code)
    if codelen is not None and 0 < size < codelen:
        huffman_code += '0' * (codelen - size)
    return size, huffman_code


def dc_bit_decode(bit_tuple):
    size, bits = bit_tuple
    num = huffman_to_num(bits[:size])
    return (0, num)


def ac_bit_encode(rle_tuple, codelen):
    huffman_code = num_to_huffman(rle_tuple[1])
    lenhuffcode = len(huffman_code)
    if 0 < len(huffman_code) < codelen:
        # 此时需要进行huffman代码补全
        fixcode = '0' * (codelen - len(huffman_code))
        huffman_code = huffman_code + fixcode
    return (hex(rle_tuple[0])[2:] + hex(lenhuffcode)[2:], huffman_code)


def ac_bit_decode(bit_tuple):
    if int(bit_tuple[0][1], 16) != len(bit_tuple[1]):
        huffcode = bit_tuple[1][0:int(bit_tuple[0][1], 16)]
    else:
        huffcode = bit_tuple[1]
    num = huffman_to_num(huffcode)
    return (int(bit_tuple[0][0], base=16), num)


def bit_encode(rle_list, codelen=0):
    # DC系数的编码
    bit_list = []
    bit_list.append(dc_bit_encode(rle_list[0], codelen))
    for item in rle_list[1:]:
        bit_list.append(ac_bit_encode(item, codelen))
    return bit_list

def bit_decode1(bit_list):
    rle_list = []
    # rle_list.append(dc_bit_decode(bit_list[0]))
    rle_list.append((0, bit_list[0][1]))
    for item in bit_list[1:]:
        # rle_list.append(ac_bit_decode(item)) and int(item[0][0], 16) == 15
        if isinstance(item[1], str) and len(item[1]) == 0:
            rle_list.append((int(item[0][0], 16), 0))
        elif 0 < int(item[0][1], 16) < 3:
            rle_list.append((int(item[0][0], 16), item[1] >> (3-int(item[0][1], 16))))
        else:
            rle_list.append((int(item[0][0], 16), item[1]))
    return rle_list


def bit_decode(bit_list):
    rle_list = []
    rle_list.append(dc_bit_decode(bit_list[0]))
    for item in bit_list[1:]:
        rle_list.append(ac_bit_decode(item))
    return rle_list


if __name__ == "__main__":
    test = [(0, 35), (0, 7), (3, -6), (0, -2), (2, -9), (15, 0), (2, 8), (0, 0)]
    bit = bit_encode(test)
    print(bit)
    rle = bit_decode(bit)
    print(rle)
