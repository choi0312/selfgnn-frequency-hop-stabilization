
# -*- coding: utf-8 -*-
import os
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")

import tensorflow.compat.v1 as tf
tf.disable_v2_behavior()
import numpy as np


def dense_last_dim(x, out_dim, name, activation=None):
    in_dim = int(x.get_shape()[-1])
    with tf.variable_scope(name, reuse=tf.AUTO_REUSE):
        w = tf.get_variable(
            "kernel",
            shape=[in_dim, out_dim],
            dtype=tf.float32,
            initializer=tf.glorot_uniform_initializer()
        )
        b = tf.get_variable(
            "bias",
            shape=[out_dim],
            dtype=tf.float32,
            initializer=tf.zeros_initializer()
        )
        y = tf.tensordot(x, w, axes=[[-1], [0]]) + b
        if activation == "tanh":
            y = tf.tanh(y)
        return y


class AdditiveAttention(object):
    def __init__(self, query_vector_dim, candidate_vector_dim, writer=None, tag=None, names=None):
        self.query_vector_dim = query_vector_dim
        self.candidate_vector_dim = candidate_vector_dim
        with tf.variable_scope("additive_attention_query", reuse=tf.AUTO_REUSE):
            self.attention_query_vector = tf.get_variable(
                "query",
                shape=[query_vector_dim, 1],
                dtype=tf.float32,
                initializer=tf.random_uniform_initializer(minval=-0.1, maxval=0.1)
            )

    def attention(self, candidate_vector):
        with tf.variable_scope("additive_attention", reuse=tf.AUTO_REUSE):
            dense = dense_last_dim(candidate_vector, self.query_vector_dim, name="dense")
            temp = tf.tanh(dense)
            candidate_weights = tf.nn.softmax(
                tf.squeeze(tf.matmul(temp, self.attention_query_vector), axis=2),
                axis=1
            )
            target = tf.squeeze(tf.matmul(tf.expand_dims(candidate_weights, 1), candidate_vector), 1)
            return target


class ScaledDotProductAttention(object):
    def __init__(self, d_k):
        self.d_k = d_k

    def attention(self, Q, K, V, attn_mask=None):
        with tf.name_scope("scaled_attention"):
            scores = tf.matmul(Q, tf.transpose(K, perm=[0, 1, 3, 2])) / np.sqrt(self.d_k)
            scores = tf.exp(scores)
            if attn_mask is not None:
                scores = scores * attn_mask
            attn = scores / (tf.expand_dims(tf.reduce_sum(scores, axis=-1), -1) + 1e-8)
            context = tf.matmul(attn, V)
            return context, attn


class MultiHeadSelfAttention(object):
    _scope_counter = 0
    def __init__(self, d_model, num_attention_heads):
        self.d_model = d_model
        self.num_attention_heads = num_attention_heads
        assert d_model % num_attention_heads == 0
        self.d_k = d_model // num_attention_heads
        self.d_v = d_model // num_attention_heads
        self.scope = "mhsa_%d" % MultiHeadSelfAttention._scope_counter
        MultiHeadSelfAttention._scope_counter += 1

    def attention(self, Q, K=None, V=None, length=None):
        if K is None:
            K = Q
        if V is None:
            V = Q

        with tf.variable_scope(self.scope, reuse=tf.AUTO_REUSE):
            batch_size = tf.shape(Q)[0]
            cand_num = tf.shape(Q)[1]

            W_Q = dense_last_dim(Q, self.d_model, name="q_dense")
            W_K = dense_last_dim(K, self.d_model, name="k_dense")
            W_V = dense_last_dim(V, self.d_model, name="v_dense")

            q_s = tf.transpose(
                tf.reshape(W_Q, [batch_size, cand_num, self.num_attention_heads, self.d_k]),
                perm=[0, 2, 1, 3]
            )
            k_s = tf.transpose(
                tf.reshape(W_K, [batch_size, cand_num, self.num_attention_heads, self.d_k]),
                perm=[0, 2, 1, 3]
            )
            v_s = tf.transpose(
                tf.reshape(W_V, [batch_size, cand_num, self.num_attention_heads, self.d_v]),
                perm=[0, 2, 1, 3]
            )

            context, attn = ScaledDotProductAttention(self.d_k).attention(q_s, k_s, v_s)
            context = tf.reshape(
                tf.transpose(context, perm=[0, 2, 1, 3]),
                [batch_size, cand_num, self.num_attention_heads * self.d_v]
            )
            return context
